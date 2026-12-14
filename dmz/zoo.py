"""Load released weights: weights/<name>.pt (a state dict) + weights/<name>.meta.json (its architecture spec)."""
import json

import torch

from .models import build


def load_run(pt_path, device="cpu"):
    meta = json.load(open(pt_path.replace(".pt", ".meta.json")))
    m = build(meta["spec"])
    m.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    return m.to(device).eval(), meta
