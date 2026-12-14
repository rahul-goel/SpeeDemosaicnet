#!/bin/bash
# Download the test data into data/ (~0.7 GB downloaded, ~0.5 GB kept). Pass --video to also fetch the
# 1.5 GB Park Joy sequence used by the demo's video tab (the webcam tab needs no data).
#   kodak24/      Kodak PhotoCD suite (24 PNG)
#   calib/        int8 calibration: every 8th Gharbi val patch, moire + HDR-VDP (500 PNG). Held out from training
#                 and not a test set here.
#   moire_test/   Gharbi et al. 2016 moire test set (1000 PNG, 128x128): only the archive's first part
#                 (datasets.z01, 256 MB) is fetched; images/test/moire and images/val live there. Its offsets come from the
#                 zip central directory, which starts in datasets.z333 and ends in datasets.zip.
#   div2k/        DIV2K validation HR (100 PNG)
#   video/        Park Joy 1080p50 (SVT, via Xiph.org), 500 frames y4m
set -euo pipefail
D="$(cd "$(dirname "$0")/../.." && pwd)/data"
G=https://data.csail.mit.edu/graphics/demosaicnet
mkdir -p "$D"/{kodak24,div2k} && cd "$D"

for i in $(seq -w 1 24); do [ -f kodak24/kodim$i.png ] || curl -sSf -o kodak24/kodim$i.png https://r0k.us/graphics/kodak/kodak/kodim$i.png; done

if [ ! -d moire_test ] || [ ! -d calib ]; then
  T=$(mktemp -d)
  for p in datasets.z01 datasets.z333 datasets.zip; do curl -sSf -o "$T/$p" "$G/$p"; done
  python3 - "$T" <<'EOF'
import os, struct, sys, zlib
t = sys.argv[1]
cd = open(f"{t}/datasets.z333", "rb").read()
eocd = open(f"{t}/datasets.zip", "rb").read()
z64 = eocd.rfind(b"PK\x06\x06")
cd_off = struct.unpack("<Q", eocd[z64 + 48:z64 + 56])[0]  # central directory offset within its first disk
cd = cd[cd_off:] + eocd
buf, p, n = open(f"{t}/datasets.z01", "rb").read(), 0, {}
want = {"images/test/moire/": "moire_test", "images/val/moire/": "calib", "images/val/hdrvdp/": "calib"}
want = {k: v for k, v in want.items() if not os.path.isdir(v)}
for v in set(want.values()):
    os.makedirs(v + ".part", exist_ok=True)
while cd[p:p + 4] == b"PK\x01\x02":
    cm, = struct.unpack("<H", cd[p + 10:p + 12])
    cs, = struct.unpack("<I", cd[p + 20:p + 24])
    nl, el, cl, dsk = struct.unpack("<HHHH", cd[p + 28:p + 36])
    off, = struct.unpack("<I", cd[p + 42:p + 46])
    name = cd[p + 46:p + 46 + nl].decode()
    k, base = next((x for x in want if name.startswith(x)), None), os.path.basename(name)
    if k and cs and dsk == 0 and (want[k] != "calib" or int(base[:-4]) % 8 == 0):
        a, b = struct.unpack("<HH", buf[off + 26:off + 30])
        d = buf[off + 30 + a + b:off + 30 + a + b + cs]
        out = f"{want[k]}.part/{k.split('/')[-2]}_{base}" if want[k] == "calib" else f"{want[k]}.part/{base}"
        open(out, "wb").write(zlib.decompress(d, -15) if cm == 8 else d)
        n[want[k]] = n.get(want[k], 0) + 1
    p += 46 + nl + el + cl
for v in n:
    os.rename(v + ".part", v)
print(n)
EOF
  rm -rf "$T"
fi

if [ ! -d div2k/DIV2K_valid_HR ]; then
  curl -sSf -o div2k/v.zip https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip
  unzip -q div2k/v.zip -d div2k && rm div2k/v.zip
fi

if [ "${1:-}" = "--video" ]; then
  mkdir -p video
  [ -f video/park_joy_1080p50.y4m ] || curl -sSf -o video/park_joy_1080p50.y4m https://media.xiph.org/video/derf/y4m/park_joy_1080p50.y4m
fi
