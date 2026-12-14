"""Demo server: demosaic test images and video frames on this Mac with Core ML.

    .venv/bin/python demo/web/server.py        # then open http://127.0.0.1:8000

Every input is re-mosaicked to a GRBG Bayer raw, then demosaicked by the chosen method on the chosen
compute unit (Neural Engine / GPU / CPU). Latency = wall time of one Core ML predict() call from
Python, input/output copies included. PSNR is against the original image, 8 px border excluded.
"""
import asyncio
import base64
import io
import json
import os
import statistics
import struct

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from methods import BY_ID, METHODS, ROOT
from runtime import UNIT_LABEL, Pool, machine, psnr, rgb_to_raw, to8
from suites import VIDEO, VideoReader, load_rgb, load_suites

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(ROOT, "results/demo_eval.json")
REPEATS = 5

app = FastAPI()
pool = Pool()
suites = load_suites()
MACHINE = machine()
_thumbs = {}


def units_of(m):
    return ["gpu", "cpu"] if m["precision"] == "fp32" else ["ane", "gpu", "cpu"]


def method(mid, unit):
    if mid not in BY_ID:
        raise HTTPException(404, f"unknown method {mid}")
    if unit not in units_of(BY_ID[mid]):
        raise HTTPException(400, f"{BY_ID[mid]['label']} cannot run on the {UNIT_LABEL.get(unit, unit)}")
    return BY_ID[mid]


def image(suite, index):
    try:
        return load_rgb(suites[suite]["files"][index])
    except (KeyError, IndexError):
        raise HTTPException(404, "no such image")


def png(a, level=1):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG", compress_level=level)
    return b.getvalue()


def mosaic_rgb(raw):
    out = np.zeros((*raw.shape, 3), np.float32)
    out[0::2, 0::2, 1] = raw[0::2, 0::2]
    out[0::2, 1::2, 0] = raw[0::2, 1::2]
    out[1::2, 0::2, 2] = raw[1::2, 0::2]
    out[1::2, 1::2, 1] = raw[1::2, 1::2]
    return out


def placement_text(mid, shape, unit):
    p = pool.plan(mid, shape, unit)
    n = sum(p.values())
    return ", ".join(f"{v}/{n} ops on {UNIT_LABEL.get(k, k)}" for k, v in sorted(p.items(), key=lambda kv: -kv[1]))


@app.get("/api/info")
def info():
    return {
        "machine": MACHINE,
        "methods": [dict(id=m["id"], group=m["group"], label=m["label"], precision=m["precision"],
                         params=m.get("params"), macs=m.get("macs"), units=units_of(m)) for m in METHODS],
        "units": UNIT_LABEL,
        "suites": {k: dict(label=s["label"], desc=s["desc"], names=s["names"]) for k, s in suites.items()},
        "video": {k: VIDEO[k] for k in ("label", "cite", "fps", "w", "h")},
        "eval": json.load(open(EVAL)) if os.path.exists(EVAL) else None,
        "repeats": REPEATS,
    }


@app.get("/api/thumb/{suite}/{index}")
def thumb(suite: str, index: int):
    k = (suite, index)
    if k not in _thumbs:
        im = Image.fromarray(image(suite, index))
        im.thumbnail((160, 160), Image.NEAREST if im.width <= 128 else Image.LANCZOS)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=85)
        _thumbs[k] = b.getvalue()
    return Response(_thumbs[k], media_type="image/jpeg")


@app.get("/api/input/{suite}/{index}")
def inputs(suite: str, index: int):
    gt = image(suite, index)
    mos = to8(mosaic_rgb(rgb_to_raw(gt)))
    return {"gt": "data:image/png;base64," + base64.b64encode(png(gt)).decode(),
            "mosaic": "data:image/png;base64," + base64.b64encode(png(mos)).decode()}


class RunReq(BaseModel):
    suite: str
    index: int
    method: str
    unit: str


@app.post("/api/run")
def run(r: RunReq):
    m = method(r.method, r.unit)
    gt = image(r.suite, r.index)
    raw = rgb_to_raw(gt)
    pool.run(m["id"], raw, r.unit)  # warm-up call, not timed
    out, ms = pool.run(m["id"], raw, r.unit, REPEATS)
    err = np.abs(out - gt.astype(np.float32) / 255).mean(-1)
    return {
        "method": m["label"], "unit": UNIT_LABEL[r.unit], "shape": raw.shape,
        "psnr": psnr(out, gt), "ms": statistics.median(ms), "ms_all": ms,
        "placement": placement_text(m["id"], raw.shape, r.unit),
        "out": "data:image/png;base64," + base64.b64encode(png(to8(out))).decode(),
        "err": "data:image/png;base64," + base64.b64encode(png(to8(err * 8))).decode(),
    }


class CompareReq(BaseModel):
    suite: str
    index: int
    unit: str


@app.post("/api/compare")
def compare(r: CompareReq):
    """Every method on one image and one compute unit (the fp32 model falls back to the GPU on the ANE)."""
    gt = image(r.suite, r.index)
    raw = rgb_to_raw(gt)
    rows = []
    for m in METHODS:
        unit = r.unit if r.unit in units_of(m) else "gpu"
        pool.run(m["id"], raw, unit)
        out, ms = pool.run(m["id"], raw, unit, REPEATS)
        rows.append(dict(id=m["id"], group=m["group"], label=m["label"], unit=UNIT_LABEL[unit],
                         psnr=psnr(out, gt), ms=statistics.median(ms)))
    return {"shape": raw.shape, "rows": rows}


def _fit(rgb):
    """Webcam frame -> the nearest exported 16:9 shape (center crop + resize)."""
    h, w = rgb.shape[:2]
    H, W = (1080, 1920) if h >= 1080 else (720, 1280)
    if (h, w) == (H, W):
        return rgb
    s = max(H / h, W / w)
    im = Image.fromarray(rgb).resize((round(w * s), round(h * s)), Image.BILINEAR)
    x, y = (im.width - W) // 2, (im.height - H) // 2
    return np.asarray(im.crop((x, y, x + W, y + H)))


def _decode_webcam(jpg):
    return _fit(np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB")))


def infer(rgb, mid, unit):
    raw = rgb_to_raw(rgb)
    out, ms = pool.run(mid, raw, unit)
    return raw, out, ms[0], placement_text(mid, raw.shape, unit)


def encode(rgb, raw, out, view):
    shown = out if view == "output" else mosaic_rgb(raw)
    b = io.BytesIO()
    Image.fromarray(to8(shown)).save(b, "JPEG", quality=90)
    return psnr(out, rgb), b.getvalue()


@app.websocket("/ws/video")
async def video(ws: WebSocket):
    """The client sends requests: a JSON header, for the webcam as [u32 length][JSON][JPEG frame]. The server
    answers each, in order, with [u32 length][JSON stats][JPEG]. The client keeps two requests in flight, so
    the PSNR + JPEG encoding of frame k (worker thread) overlaps the inference of frame k+1; inference itself
    stays serialised and in arrival order."""
    await ws.accept()
    reader, model, replies = VideoReader(), asyncio.Lock(), asyncio.Queue()

    async def handle(data, binary):
        n = struct.unpack("<I", data[:4])[0] if binary else len(data)
        hdr = json.loads(data[4:4 + n] if binary else data)
        try:
            m = method(hdr["method"], hdr["unit"])
            async with model:  # asyncio.Lock is FIFO: frames enter the model in arrival order
                if hdr["source"] == "webcam":
                    rgb = await asyncio.to_thread(_decode_webcam, data[4 + n:])
                else:
                    rgb = await asyncio.to_thread(reader.read)
                raw, out, ms, place = await asyncio.to_thread(infer, rgb, m["id"], hdr["unit"])
                index = reader.index
            p, jpg = await asyncio.to_thread(encode, rgb, raw, out, hdr.get("view", "output"))
            stats = dict(ms=ms, psnr=p, shape=raw.shape, index=index,
                         placement=place)
        except (HTTPException, FileNotFoundError) as e:
            stats, jpg = dict(error=getattr(e, "detail", str(e))), b""
        s = json.dumps(stats).encode()
        return struct.pack("<I", len(s)) + s + jpg

    async def send():
        while True:
            await ws.send_bytes(await (await replies.get()))

    sender = asyncio.create_task(send())
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            binary = msg.get("bytes") is not None
            replies.put_nowait(asyncio.create_task(handle(msg["bytes"] if binary else msg["text"].encode(), binary)))
    except WebSocketDisconnect:
        pass
    finally:
        sender.cancel()
        reader.close()


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static/index.html"))


app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")

if __name__ == "__main__":
    # no permessage-deflate: frames are JPEG already; zlib on ~1 MB per frame cost ~20 ms
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)), ws_per_message_deflate=False)
