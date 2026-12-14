"""Test images (easy / hard / large) and the video source. Data comes from demo/web/get_data.sh."""
import glob
import os
import subprocess

import numpy as np
from PIL import Image

from methods import ROOT, SHAPES

DATA = os.path.join(ROOT, "data")
N_HARD = 24


def moire_clean():
    """The 923 Gharbi moire test patches that do not overlap training data (list in moire_test_removed.txt)."""
    removed = {l.strip() for l in open(os.path.join(os.path.dirname(__file__), "moire_test_removed.txt"))
               if l.strip() and not l.startswith("#")}
    return [f for f in sorted(glob.glob(os.path.join(DATA, "moire_test/*.png")))
            if os.path.basename(f)[:-4] not in removed]


def _hardest_moire(files):
    """The N_HARD Gharbi moire test patches with the lowest Malvar PSNR (most aliasing): a fixed,
    method-independent choice of hard cases."""
    import torch
    from dmz.mosaic import malvar
    from runtime import psnr, rgb_to_raw
    ims = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
    raw = torch.from_numpy(np.stack([rgb_to_raw(i) for i in ims]))[:, None]
    with torch.no_grad():
        out = malvar(raw).permute(0, 2, 3, 1).numpy()
    score = [psnr(o, g) for o, g in zip(out, ims)]
    return [files[i] for i in np.argsort(score)[:N_HARD]]


def load_suites():
    kodak = sorted(glob.glob(os.path.join(DATA, "kodak24/*.png")))
    moire = moire_clean()
    div2k = [f for f in sorted(glob.glob(os.path.join(DATA, "div2k/DIV2K_valid_HR/*.png")))
             if Image.open(f).size == (2040, 1356)]
    suites = {
        "easy": dict(label="Easy: Kodak24", files=kodak,
                     desc="The 24 Kodak PhotoCD images (768x512), the standard demosaicking benchmark."),
        "hard": dict(label="Hard: Gharbi moire", files=_hardest_moire(moire) if moire else [],
                     desc=f"The {N_HARD} patches (128x128) of the Gharbi et al. moire test set on which "
                          "Malvar-He-Cutler does worst (of the 923 that do not overlap training data)."),
        "large": dict(label="Large: DIV2K", files=div2k,
                      desc=f"The {len(div2k)} DIV2K validation images of size 2040x1356, full frame."),
    }
    for s in suites.values():
        s["names"] = [os.path.splitext(os.path.basename(f))[0] for f in s["files"]]
    return suites


def load_rgb(path):
    """uint8 HxWx3, cropped to even size. Every size must be one of methods.SHAPES."""
    im = np.asarray(Image.open(path).convert("RGB"))
    im = im[:im.shape[0] // 2 * 2, :im.shape[1] // 2 * 2]
    assert im.shape[:2] in SHAPES, (path, im.shape)
    return im


VIDEO = dict(path=os.path.join(DATA, "video/park_joy_1080p50.y4m"), w=1920, h=1080, fps=50,
             label="Park Joy (1080p50)",
             cite="SVT Multi-format test set, Sveriges Television (2006), via the Xiph.org Video Test Media "
                  "collection, media.xiph.org/video/derf")


class VideoReader:
    """Loops the test sequence as RGB frames, decoded by ffmpeg (BT.709 -> full-range sRGB)."""

    def __init__(self, v=VIDEO):
        self.v, self.proc, self.index = v, None, 0

    def _open(self):
        if not os.path.exists(self.v["path"]):
            raise FileNotFoundError("no test video: run demo/web/get_data.sh --video (1.5 GB), or use the webcam")
        self.proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-stream_loop", "-1", "-i", self.v["path"],
             "-vf", "scale=in_color_matrix=bt709:out_range=full", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE)

    def read(self):
        if self.proc is None:
            self._open()
        n = self.v["w"] * self.v["h"] * 3
        buf = self.proc.stdout.read(n)
        if len(buf) != n:
            raise FileNotFoundError("ffmpeg could not decode the test video (brew install ffmpeg)")
        self.index += 1
        return np.frombuffer(buf, np.uint8).reshape(self.v["h"], self.v["w"], 3)

    def close(self):
        if self.proc:
            self.proc.kill()
            self.proc = None
