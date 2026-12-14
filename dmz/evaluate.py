import numpy as np
import torch
import torch.nn.functional as F

from .mosaic import rgb_to_raw


def padded_apply(fn, raw, pad=32):
    """Reflect-pad the Bayer raw by an even amount (reflect keeps the CFA phase: -k <-> k),
    run, and crop. Lets 'same'-padded nets see real context at the image border."""
    rp = F.pad(raw, (pad, pad, pad, pad), mode="reflect")
    out = fn(rp)
    return out[..., pad:pad + raw.shape[-2], pad:pad + raw.shape[-1]]


def psnr(a, b, border=8):
    if border:
        a, b = a[..., border:-border, border:-border], b[..., border:-border, border:-border]
    mse = ((a.clamp(0, 1) - b) ** 2).flatten(1).mean(1)
    return -10 * torch.log10(mse.clamp_min(1e-12))


@torch.no_grad()
def evaluate(fn, sets, device, border=8, pad=32, batch=100, dtype=torch.float32):
    """fn: raw (B,1,H,W) -> rgb (B,3,H,W). sets: {name: list/array of uint8 HxWx3}.
    Returns {name: mean PSNR (dB)} (per-image PSNR averaged, CPSNR over RGB)."""
    res = {}
    for name, ims in sets.items():
        vals = []
        if isinstance(ims, np.ndarray) and ims.ndim == 4:  # stacked patches
            for i in range(0, len(ims), batch):
                gt = torch.from_numpy(ims[i:i + batch]).to(device).permute(0, 3, 1, 2).float() / 255
                out = padded_apply(lambda r: fn(r.to(dtype)).float(), rgb_to_raw(gt), pad)
                vals.append(psnr(out, gt, border).cpu())
        else:
            for im in ims:
                h, w = im.shape[0] // 2 * 2, im.shape[1] // 2 * 2
                gt = torch.from_numpy(np.ascontiguousarray(im[:h, :w])).to(device).permute(2, 0, 1)[None].float() / 255
                out = padded_apply(lambda r: fn(r.to(dtype)).float(), rgb_to_raw(gt), pad)
                vals.append(psnr(out, gt, border).cpu())
        res[name] = torch.cat(vals).mean().item()
    return res
