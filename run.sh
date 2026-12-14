#!/bin/bash
# One button: set up, test the weights, fetch the test data, export every model to Core ML, measure PSNR and
# latency on this Mac, write results/RESULTS.md + results/psnr_vs_latency.png, then start the live demo.
#
#   ./run.sh              everything, then the demo at http://127.0.0.1:8000   (~15-20 min the first time on an M4)
#   ./run.sh --no-demo    stop after the results
#   ./run.sh --demo       only (re)start the demo (setup and exports must exist)
#   ./run.sh --video      also fetch the 1.5 GB test video for the demo's video tab (needs ffmpeg)
#
# Every step skips work that is already done, so re-running is cheap.
set -euo pipefail
cd "$(dirname "$0")"
DEMO=1 ONLY_DEMO=0 VIDEO=""
for a in "$@"; do
  case $a in
    --no-demo) DEMO=0 ;;
    --demo) ONLY_DEMO=1 ;;
    --video) VIDEO=--video ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done
step() { printf '\n\033[1m==> [%dm%02ds] %s\033[0m\n' $((SECONDS / 60)) $((SECONDS % 60)) "$*"; }

if [ "$(uname -s)" != Darwin ]; then
  echo "This needs macOS (Core ML). On Linux: python tests/test_weights.py runs the weights in PyTorch."; exit 1
fi
[ "$(uname -m)" = arm64 ] || echo "warning: not Apple silicon, the Neural Engine is unavailable (GPU/CPU still run)"

PY=.venv/bin/python
if [ "$ONLY_DEMO" = 0 ]; then
  step "1/6 Python environment (.venv)"
  # torch + coremltools need Python 3.10-3.13. Order: $PYTHON, uv (fetches 3.12 itself), any python3.1x on PATH.
  if [ ! -x $PY ]; then
    ok() { "$1" -c 'import sys; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,13))' 2>/dev/null; }
    if [ -n "${PYTHON:-}" ]; then
      ok "$PYTHON" || { echo "PYTHON=$PYTHON is not Python 3.10-3.13"; exit 1; }
      "$PYTHON" -m venv .venv
    elif command -v uv >/dev/null; then
      uv venv -q --seed --python 3.12 .venv
    else
      for c in python3.12 python3.13 python3.11 python3.10 python3; do
        if command -v $c >/dev/null && ok $c; then $c -m venv .venv; break; fi
      done
    fi
    [ -x $PY ] || { echo "need Python 3.10-3.13: brew install uv (or python@3.12), or PYTHON=/path/to/python3.12 ./run.sh"; exit 1; }
  fi
  $PY -m pip install -q --upgrade pip
  $PY -m pip install -q -r requirements.txt

  step "2/6 Check the released weights (PyTorch)"
  $PY tests/test_weights.py

  step "3/6 Test data -> data/  (Kodak24, Gharbi moire test + calibration patches, DIV2K valid; ~1.1 GB download)"
  demo/web/get_data.sh $VIDEO

  step "4/6 Export every method to Core ML -> exports/demo/  (~7 min the first time)"
  $PY demo/web/export.py

  step "5/6 Measure PSNR and latency on this Mac -> results/demo_eval.json  (~4 min)"
  $PY demo/web/evaluate.py

  step "6/6 Tables and figure -> results/RESULTS.md, results/psnr_vs_latency.png"
  $PY scripts/make_results.py
  step "Results done"
fi

if [ "$DEMO" = 1 ]; then
  step "Live demo: open http://127.0.0.1:8000  (Ctrl-C to stop)"
  $PY demo/web/server.py
fi
