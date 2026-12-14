"""Teacher (Gharbi et al. 2016 Demosaicnet) and compact student networks.

Every deployable model here takes a single-channel Bayer raw (B,1,H,W), GRBG, H,W even,
and returns RGB (B,3,H,W). No size-dependent constants -> exports cleanly to Core ML / ONNX
with flexible shapes.
"""
import re

import demosaicnet
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mosaic import PACK_COLOR, packed_linear_kernel


# --------------------------------------------------------------------------------------
# Gharbi architecture, raw-in / same-padding / prunable widths.
# --------------------------------------------------------------------------------------
class GharbiNet(nn.Module):
    """Same graph as BayerDemosaick but (a) raw 1-ch input, (b) 'same' padding,
    (c) arbitrary per-layer widths (for channel pruning), (d) folded linear ops:
      pack conv(3->4,k2,s2) on masked mosaic == 1x1 conv on pixel_unshuffle(raw)
      residual_predictor(1x1) + ConvTranspose(k2,s2,groups=3) == 1x1 conv -> 12ch -> pixel_shuffle
    """

    def __init__(self, widths=(64,) * 15, post_width=64):
        super().__init__()
        self.widths = list(widths)
        self.post_width = post_width
        self.pack = nn.Conv2d(4, 4, 1)
        layers, cin = [], 4
        for i, w in enumerate(self.widths):
            cout = 2 * w if i == len(self.widths) - 1 else w
            layers += [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True)]
            cin = w
        self.body = nn.Sequential(*layers)
        self.to12 = nn.Conv2d(self.widths[-1], 12, 1)
        self.post = nn.Conv2d(6, post_width, 3, padding=1)
        self.out = nn.Conv2d(post_width, 3, 1)
        sel = torch.zeros(12, 4, 1, 1)  # packed raw -> masked mosaic (12 unshuffled ch)
        for k, c in enumerate(PACK_COLOR):
            sel[4 * c + k, k] = 1
        self.register_buffer("sel", sel, persistent=False)

    def forward(self, raw, return_feat=False):
        p = F.pixel_unshuffle(raw, 2)
        f = self.body(self.pack(p))
        w = self.widths[-1]
        f = f[:, :w] * f[:, w:]
        up = F.pixel_shuffle(self.to12(f), 2)
        mos = F.pixel_shuffle(F.conv2d(p, self.sel), 2)
        y = self.out(F.relu(self.post(torch.cat([mos, up], 1))))
        return (y, f) if return_feat else y

    @property
    def feat_dim(self):
        return self.widths[-1]

    def body_convs(self):
        return [m for m in self.body if isinstance(m, nn.Conv2d)]

    @classmethod
    def from_pretrained(cls):
        src = demosaicnet.BayerDemosaick(pretrained=True).state_dict()
        m = cls()
        sd = {}
        # pack: W[o, c, i, j] on masked mosaic -> W'[o, k=2i+j]
        Wp = src["main_processor.pack_mosaic.weight"]
        W1 = torch.zeros(4, 4, 1, 1)
        for k, c in enumerate(PACK_COLOR):
            i, j = divmod(k, 2)
            W1[:, k, 0, 0] = Wp[:, c, i, j]
        sd["pack.weight"], sd["pack.bias"] = W1, src["main_processor.pack_mosaic.bias"]
        for i in range(15):
            sd[f"body.{2 * i}.weight"] = src[f"main_processor.conv{i + 1}.weight"]
            sd[f"body.{2 * i}.bias"] = src[f"main_processor.conv{i + 1}.bias"]
        # residual_predictor (64->12) then ConvTranspose(12->3, k2, s2, groups=3):
        # out[c, 2y+i, 2x+j] = sum_{g in group c} U[g,0,i,j] * r[g] + bu[c]
        # => unshuffled channel 4c+2i+j = sum_g U[g,0,i,j] * (Wr[g] . f + br[g]) + bu[c]
        Wr = src["residual_predictor.weight"][:, :, 0, 0]  # (12,64)
        br = src["residual_predictor.bias"]
        U, bu = src["upsampler.weight"], src["upsampler.bias"]  # (12,1,2,2), (3,)
        A = torch.zeros(12, 12)
        b = torch.zeros(12)
        for c in range(3):
            for i in range(2):
                for j in range(2):
                    o = 4 * c + 2 * i + j
                    for g in range(4 * c, 4 * c + 4):
                        A[o, g] = U[g, 0, i, j]
                    b[o] = bu[c]
        sd["to12.weight"] = (A @ Wr)[:, :, None, None]
        sd["to12.bias"] = A @ br + b
        sd["post.weight"] = src["fullres_processor.post_conv.weight"]
        sd["post.bias"] = src["fullres_processor.post_conv.bias"]
        sd["out.weight"] = src["fullres_processor.output.weight"]
        sd["out.bias"] = src["fullres_processor.output.bias"]
        m.load_state_dict(sd)
        return m


# --------------------------------------------------------------------------------------
# Students
# --------------------------------------------------------------------------------------
class DSBlock(nn.Module):  # MobileNetV1 depthwise-separable
    def __init__(self, w):
        super().__init__()
        self.dw = nn.Conv2d(w, w, 3, padding=1, groups=w)
        self.pw = nn.Conv2d(w, w, 1)

    def forward(self, x):
        return F.relu(self.pw(F.relu(self.dw(x))))


class IRBlock(nn.Module):  # MobileNetV2 inverted residual (linear bottleneck)
    def __init__(self, w, e):
        super().__init__()
        self.exp = nn.Conv2d(w, w * e, 1)
        self.dw = nn.Conv2d(w * e, w * e, 3, padding=1, groups=w * e)
        self.proj = nn.Conv2d(w * e, w, 1)

    def forward(self, x):
        return x + self.proj(F.relu(self.dw(F.relu(self.exp(x)))))


class StudentNet(nn.Module):
    """raw -> pixel_unshuffle (4ch, half-res) -> stem 3x3 -> body -> 3x3 head (12ch)
    + learnable linear 3x3 skip (initialised to bilinear demosaicking) -> pixel_shuffle.

    block: 'conv' (plain 3x3+ReLU, like the teacher), 'ds' (MobileNetV1), 'ir' (MobileNetV2).
    depth = number of half-res blocks including the stem.
    uw, ud ('conv' only, spec token 'u<uw>x<ud>'): two-scale body. A quarter-res branch leaves right after
    the stem activation h0: pixel_unshuffle(2) -> 1x1 (4*width -> uw) -> ud x (3x3 uw->uw + act)
    -> 1x1 (uw -> 4*width) -> pixel_shuffle(2), and rejoins by addition: body input = h0 + branch(h0).
    Needs H, W % 4 == 0. Off by default; other specs are built exactly as before.
    """

    def __init__(self, block="conv", depth=6, width=24, expand=2, skip=True, post=0, leaky=0, uw=0, ud=0):
        super().__init__()
        self.cfg = dict(block=block, depth=depth, width=width, expand=expand, skip=skip, post=post, leaky=leaky,
                        uw=uw, ud=ud)
        if (uw or ud) and block != "conv":
            raise ValueError("the two-scale branch (u) only applies to the 'conv' block")
        if bool(uw) != bool(ud):
            raise ValueError("two-scale branch needs both uw and ud")
        # leaky = slope*100 of LeakyReLU (0 -> plain ReLU); counters dying-ReLU channels in thin nets
        self.slope = leaky / 100.0
        self.stem = nn.Conv2d(4, width, 3, padding=1)
        self.ud = ud
        if ud:  # quarter-res branch (see docstring); created only when used, so other specs are unchanged
            self.qdown = nn.Conv2d(4 * width, uw, 1)
            q = []
            for _ in range(ud):
                q += [nn.Conv2d(uw, uw, 3, padding=1),
                      nn.LeakyReLU(self.slope, inplace=True) if leaky else nn.ReLU(inplace=True)]
            self.qbody = nn.Sequential(*q)
            self.qup = nn.Conv2d(uw, 4 * width, 1)
        blocks = []
        for _ in range(depth - 1):
            if block == "conv":
                act = nn.LeakyReLU(self.slope, inplace=True) if leaky else nn.ReLU(inplace=True)
                blocks += [nn.Conv2d(width, width, 3, padding=1), act]
            elif block == "ds":
                blocks.append(DSBlock(width))
            elif block == "ir":
                blocks.append(IRBlock(width, expand))
            else:
                raise ValueError(block)
        self.body = nn.Sequential(*blocks)
        self.head = nn.Conv2d(width, 12, 3, padding=1)
        self.skip = nn.Conv2d(4, 12, 3, padding=1, bias=False) if skip else None
        if skip:
            with torch.no_grad():
                self.skip.weight.copy_(packed_linear_kernel())
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        self.feat_dim = width
        self.post = post
        if post:  # optional full-res refinement (like the teacher's post_conv), residual, zero-init
            sel = torch.zeros(12, 4, 1, 1)
            for k, c in enumerate(PACK_COLOR):
                sel[4 * c + k, k] = 1
            self.register_buffer("sel", sel, persistent=False)
            self.post1 = nn.Conv2d(6, post, 3, padding=1)
            self.post2 = nn.Conv2d(post, 3, 1)
            nn.init.zeros_(self.post2.weight)
            nn.init.zeros_(self.post2.bias)

    def forward(self, raw, return_feat=False):
        p = F.pixel_unshuffle(raw, 2)
        h = self.stem(p)
        h = F.leaky_relu(h, self.slope) if self.slope else F.relu(h)
        if self.ud:  # two-scale: leaves after the stem activation, rejoins (add) before the body
            h = h + F.pixel_shuffle(self.qup(self.qbody(self.qdown(F.pixel_unshuffle(h, 2)))), 2)
        f = self.body(h)
        y = self.head(f)
        if self.skip is not None:
            y = y + self.skip(p)
        y = F.pixel_shuffle(y, 2)
        if self.post:
            mos = F.pixel_shuffle(F.conv2d(p, self.sel), 2)
            y = y + self.post2(F.relu(self.post1(torch.cat([mos, y], 1))))
        return (y, f) if return_feat else y


def build(spec):
    """'conv-d6-w24', 'ds-d8-w32', 'ir-d6-w16-e3', 'gharbi' (teacher), 'gharbi-w16x15-p16',
    'conv-d4-w24-u64x4-l10' (two-scale ANE student: quarter-res branch of width 64, 4 layers)."""
    if spec == "gharbi":
        return GharbiNet.from_pretrained()
    m = re.fullmatch(r"gharbi-w(\d+)x(\d+)-p(\d+)", spec)
    if m:
        w, d, p = map(int, m.groups())
        return GharbiNet([w] * d, p)
    parts = spec.split("-")
    kw = dict(block=parts[0])
    for t in parts[1:]:
        mu = re.fullmatch(r"u(\d+)x(\d+)", t)
        if mu:  # two-scale body: quarter-res branch of width uw, ud layers
            kw["uw"], kw["ud"] = int(mu.group(1)), int(mu.group(2))
            continue
        key = {"d": "depth", "w": "width", "e": "expand", "p": "post", "l": "leaky"}[t[0]]
        kw[key] = int(t[1:])
    return StudentNet(**kw)


def macs_per_pixel(model, h=64, w=64):
    """Multiply-accumulates per *output* pixel, counted with forward hooks on conv layers."""
    total = [0]

    def hook(mod, inp, out):
        k = mod.weight.shape[1] * mod.weight.shape[2] * mod.weight.shape[3]
        total[0] += out.numel() * k

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    with torch.no_grad():
        model(torch.zeros(1, 1, h, w))
    for x in hs:
        x.remove()
    return total[0] / (h * w)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
