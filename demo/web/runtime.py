"""Core ML execution, op placement and machine description for the demo."""
import os
import platform
import subprocess
import threading
import time
from collections import Counter

import coremltools as ct
import numpy as np
import torch
from coremltools.models.compute_plan import MLComputePlan

from methods import package_path

UNITS = {"ane": ct.ComputeUnit.CPU_AND_NE, "gpu": ct.ComputeUnit.CPU_AND_GPU, "cpu": ct.ComputeUnit.CPU_ONLY}
UNIT_LABEL = {"ane": "Neural Engine", "gpu": "GPU", "cpu": "CPU"}


def _sh(*cmd):
    try:
        return subprocess.check_output(cmd, text=True).strip()
    except Exception:  # noqa: BLE001
        return ""


def machine():
    gpu = _sh("system_profiler", "SPDisplaysDataType")
    gpu_cores = next((l.split(":")[1].strip() for l in gpu.splitlines() if "Total Number of Cores" in l), "?")
    return {
        "chip": _sh("sysctl", "-n", "machdep.cpu.brand_string"),
        "model": _sh("sysctl", "-n", "hw.model"),
        "cpu": f"{_sh('sysctl', '-n', 'hw.perflevel0.physicalcpu')}P + {_sh('sysctl', '-n', 'hw.perflevel1.physicalcpu')}E cores",
        "gpu": f"{gpu_cores}-core GPU",
        "ram_gb": int(_sh("sysctl", "-n", "hw.memsize") or 0) // 2**30,
        "os": f"macOS {platform.mac_ver()[0]}",
        "coremltools": ct.__version__,
    }


def placement(path, unit):
    """Count the model's compute ops by the device Core ML's compute plan prefers for them."""
    plan = MLComputePlan.load_from_path(ct.models.utils.compile_model(path), compute_units=UNITS[unit])
    c = Counter()
    for fn in plan.model_structure.program.functions.values():
        for op in fn.block.operations:
            if op.operator_name == "const" or "constexpr_" in op.operator_name:
                continue  # weights, decompressed at load time; not executed per prediction
            u = plan.get_compute_device_usage_for_mlprogram_operation(op)
            name = type(u.preferred_compute_device).__name__ if u else "n/a"
            c[{"MLNeuralEngineComputeDevice": "ane", "MLGPUComputeDevice": "gpu",
               "MLCPUComputeDevice": "cpu"}.get(name, name)] += 1
    return dict(c)


class Pool:
    """Loaded (method, shape, unit) models. Core ML predictions are serialised by one lock so that
    concurrent requests never share the accelerator and distort each other's timings."""

    def __init__(self):
        self.models, self.plans = {}, {}
        self.lock = threading.Lock()

    def get(self, method, shape, unit):
        k = (method, shape, unit)
        if k not in self.models:
            path = package_path(method, shape)
            if not os.path.exists(path):
                raise FileNotFoundError(f"{os.path.basename(path)} missing: run demo/web/export.py")
            t = time.perf_counter()
            ml = ct.models.MLModel(path, compute_units=UNITS[unit])
            ml.predict({"raw": np.zeros((1, 1, *shape), np.float32)})
            self.models[k] = ml
            print(f"loaded {method} {shape} {unit} in {time.perf_counter() - t:.1f}s", flush=True)
        return self.models[k]

    def plan(self, method, shape, unit):
        k = (method, shape, unit)
        if k not in self.plans:
            self.plans[k] = placement(package_path(method, shape), unit)
        return self.plans[k]

    def run(self, method, raw, unit, repeats=1):
        """raw: HxW float32 -> (HxWx3 float32 rgb, list of per-call ms)."""
        ml = self.get(method, raw.shape, unit)
        x = {"raw": raw[None, None]}
        times = []
        with self.lock:
            for _ in range(repeats):
                t = time.perf_counter()
                y = ml.predict(x)["rgb"]
                times.append((time.perf_counter() - t) * 1000)
        return y[0].transpose(1, 2, 0), times


def rgb_to_raw(rgb):
    """uint8 HxWx3 -> float32 HxW GRBG raw in [0,1] (H, W cropped to even)."""
    h, w = rgb.shape[0] // 2 * 2, rgb.shape[1] // 2 * 2
    x = rgb[:h, :w]
    raw = np.empty((h, w), np.float32)
    raw[0::2, 0::2] = x[0::2, 0::2, 1]
    raw[0::2, 1::2] = x[0::2, 1::2, 0]
    raw[1::2, 0::2] = x[1::2, 0::2, 2]
    raw[1::2, 1::2] = x[1::2, 1::2, 1]
    return raw * np.float32(1 / 255)


def psnr(out, gt_u8, border=8):
    """PSNR (dB) of float [0,1] output vs uint8 ground truth, 8 px border excluded (project protocol).
    torch CPU ops: multithreaded, so a 1080p frame costs ~3 ms instead of ~7 ms with numpy."""
    a = torch.from_numpy(out)[border:-border, border:-border].clamp(0, 1)
    b = torch.from_numpy(gt_u8)[border:out.shape[0] - border, border:out.shape[1] - border].float().mul_(1 / 255)
    return float(-10 * torch.log10(torch.mean((a - b) ** 2) + 1e-12))


def to8(x):
    """float [0,1] HxWx3 -> uint8."""
    return torch.from_numpy(x).clamp(0, 1).mul_(255).add_(0.5).to(torch.uint8).numpy()
