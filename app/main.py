"""Sentinel: real-time multi-threat detection server.

Live sources (webcam, local video file) are played locally in the browser and only small
JPEG frames go up / tiny JSON boxes come down. The server keeps ONLY the newest frame per
client, so latency never accumulates. Server-paced sources (demo scenes, AVI fallback)
stream JPEG + JSON. Inference always runs in worker threads, never on the event loop.
"""
import asyncio
import json
import logging
import os
import re
import struct
import tempfile
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Response, UploadFile, WebSocket
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import demo
from .model_manager import ModelManager
from .pipeline import DEFAULTS, Pipeline, sanitize
from .selftest import run_selftest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("sentinel")

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", Path(tempfile.gettempdir()) / "sentinel_uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "300"))
ALLOWED_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
STREAM_MAX_W = 640
START = time.time()

manager = ModelManager()
state = {"selftest": None}
EVENTS = deque(maxlen=500)
EVENTS_LOCK = threading.Lock()


def record_events(events, source):
    out = []
    for e in events:
        item = dict(e, id=uuid.uuid4().hex[:10], source=source,
                    ts=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        out.append(item)
        with EVENTS_LOCK:
            EVENTS.append(item)
    return out


@asynccontextmanager
async def lifespan(app):
    cv2.setNumThreads(2)

    def boot():
        try:
            try:
                import torch
                torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
            except Exception as e:  # noqa: BLE001
                log.warning("torch unavailable: %s (OpenCV fallbacks will be used)", e)
            manager.load_all()
            state["selftest"] = run_selftest(manager, app)
            log.info("boot self-test: %s", state["selftest"]["overall"])
        except Exception:  # noqa: BLE001
            log.exception("boot thread failed")
            manager.ready = True

    threading.Thread(target=boot, daemon=True, name="boot").start()
    yield


app = FastAPI(title="Sentinel", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --------------------------------------------------------------------------- sessions
class Session:
    def __init__(self, source):
        self.source = source
        self.pipe = Pipeline(manager)
        self.raw_settings = {}
        self.settings = sanitize({})
        self.need_reset = False
        self.paused = False
        self.fps = 0.0
        self._last = None

    def apply(self, msg):
        t = msg.get("t")
        if t == "settings":
            self.raw_settings.update(msg.get("settings") or {})
            self.settings = sanitize(self.raw_settings)
        elif t == "reset":
            self.need_reset = True
        elif t == "pause":
            self.paused = True
        elif t == "resume":
            self.paused = False

    def _run(self, frame, now=None):
        if self.need_reset:
            self.need_reset = False
            self.pipe.reset()
        res = self.pipe.process(frame, self.settings, now)
        t = time.perf_counter()
        if self._last is not None:
            inst = 1.0 / max(1e-3, t - self._last)
            self.fps = inst if self.fps == 0 else 0.8 * self.fps + 0.2 * inst
        self._last = t
        h, w = frame.shape[:2]
        return {"t": "result", "dets": res["detections"], "alerts": res["alerts"], "active": res["active"],
                "events": record_events(res["events"], self.source), "ms": res["infer_ms"],
                "fps": round(self.fps, 1), "ready": manager.ready, "w": w, "h": h}

    def handle_bytes(self, data):
        """data = 4-byte big-endian sequence number + JPEG."""
        seq = struct.unpack(">I", data[:4])[0]
        frame = cv2.imdecode(np.frombuffer(data, np.uint8, offset=4), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        payload = self._run(frame)
        payload["seq"] = seq
        return payload

    def handle_source(self, reader, target):
        frame = reader.read(target)
        if frame is None:
            return None
        payload = self._run(frame, now=reader.idx / reader.fps)
        payload["p"] = reader.progress()
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        return payload, (buf.tobytes() if ok else b"")


class FileReader:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ValueError("Could not open this video file")
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 0
        self.fps = fps if 1 <= fps <= 120 else 25.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.idx = 0
        self.loop = False

    def read(self, target):
        while self.idx < target:
            if not self.cap.grab():
                return None
            self.idx += 1
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.idx += 1
        h, w = frame.shape[:2]
        if w > STREAM_MAX_W:
            frame = cv2.resize(frame, (STREAM_MAX_W, int(h * STREAM_MAX_W / w)), interpolation=cv2.INTER_AREA)
        return frame

    def progress(self):
        return round(self.idx / self.total, 4) if self.total else 0.0

    def close(self):
        self.cap.release()


class SceneReader:
    def __init__(self, name):
        self.name = name
        self.fps = float(demo.FPS)
        self.total = demo.SCENES[name]["seconds"] * demo.FPS
        self.idx = 0
        self.loop = True
        self.gen = demo.make_scene(name, manager.sample_images)

    def read(self, target):
        try:
            while self.idx < target:
                next(self.gen)
                self.idx += 1
            frame = next(self.gen)
        except StopIteration:
            self.gen = demo.make_scene(self.name, manager.sample_images)
            frame = next(self.gen)
        self.idx += 1
        return frame

    def progress(self):
        return round((self.idx % self.total) / self.total, 4)

    def close(self):
        pass


# --------------------------------------------------------------------------- websockets
async def _send(ws, obj):
    await ws.send_text(json.dumps(obj, separators=(",", ":")))


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    """Client uploads JPEG frames (seq-prefixed); server answers with JSON detections.
    Only the newest unprocessed frame is kept, so a slow server drops frames instead of lagging."""
    await ws.accept()
    sess = Session("webcam")
    slot = {"data": None}
    wake, closed = asyncio.Event(), asyncio.Event()

    async def receiver():
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    slot["data"] = msg["bytes"]
                    wake.set()
                elif msg.get("text"):
                    try:
                        sess.apply(json.loads(msg["text"]))
                    except Exception:  # noqa: BLE001
                        pass
        except Exception:  # noqa: BLE001
            pass
        finally:
            closed.set()
            wake.set()

    rtask = asyncio.create_task(receiver())
    try:
        await _send(ws, {"t": "hello", "ready": manager.ready})
        while not closed.is_set():
            await wake.wait()
            wake.clear()
            data, slot["data"] = slot["data"], None
            if data is None or len(data) < 8:
                continue
            try:
                payload = await run_in_threadpool(sess.handle_bytes, data)
            except Exception as e:  # noqa: BLE001
                log.exception("frame error")
                payload = {"t": "error", "msg": str(e), "seq": struct.unpack(">I", data[:4])[0]}
            if payload is not None:
                await _send(ws, payload)
    except Exception:  # noqa: BLE001
        pass
    finally:
        rtask.cancel()
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket, src: str = ""):
    """Server-paced sources: demo scenes and uploaded files the browser cannot play (e.g. AVI)."""
    await ws.accept()
    reader = None
    try:
        if src.startswith("demo:") and src[5:] in demo.SCENES:
            reader = SceneReader(src[5:])
            sess = Session("demo")
        elif src.startswith("file:") and re.fullmatch(r"[0-9a-f]{10}", src[5:]):
            matches = list(UPLOAD_DIR.glob(f"{src[5:]}.*"))
            if not matches:
                raise ValueError("Uploaded file not found (it may have expired)")
            reader = FileReader(matches[0])
            sess = Session("file")
        else:
            raise ValueError("Unknown source")
    except Exception as e:  # noqa: BLE001
        await _send(ws, {"t": "error", "msg": str(e)})
        await ws.close()
        return

    closed = asyncio.Event()

    async def listener():
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("text"):
                    try:
                        sess.apply(json.loads(msg["text"]))
                    except Exception:  # noqa: BLE001
                        pass
        except Exception:  # noqa: BLE001
            pass
        finally:
            closed.set()

    ltask = asyncio.create_task(listener())
    t0 = time.monotonic()
    try:
        await _send(ws, {"t": "hello", "ready": manager.ready, "fps": reader.fps})
        while not closed.is_set():
            if sess.paused:
                await asyncio.sleep(0.05)
                t0 += 0.05
                continue
            target = int((time.monotonic() - t0) * reader.fps)
            if reader.idx > target:
                await asyncio.sleep(min(0.05, (reader.idx - target) / reader.fps))
                continue
            try:
                out = await run_in_threadpool(sess.handle_source, reader, target)
            except Exception as e:  # noqa: BLE001
                log.exception("stream error")
                await _send(ws, {"t": "error", "msg": str(e)})
                break
            if out is None:
                await _send(ws, {"t": "end"})
                break
            payload, jpeg = out
            await _send(ws, payload)
            await ws.send_bytes(jpeg)
    except Exception:  # noqa: BLE001
        pass
    finally:
        ltask.cancel()
        reader.close()
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- http api
@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/health")
async def health():
    return {"status": "ok", "ready": manager.ready, "phase": manager.phase,
            "uptime_s": round(time.time() - START, 1), "opencv": cv2.__version__,
            "models": manager.info, "selftest": state["selftest"], "log": manager.log_lines[-10:],
            "events": len(EVENTS)}


@app.get("/api/config")
async def config():
    return {"defaults": DEFAULTS, "max_upload_mb": MAX_UPLOAD_MB,
            "scenes": [{"id": k, "title": v["title"]} for k, v in demo.SCENES.items()]}


@app.post("/api/selftest")
async def selftest():
    result = await run_in_threadpool(run_selftest, manager, app)
    state["selftest"] = result
    return result


@app.get("/api/events")
async def get_events(limit: int = 100):
    with EVENTS_LOCK:
        return list(EVENTS)[-max(1, min(500, limit)):]


@app.delete("/api/events")
async def clear_events():
    with EVENTS_LOCK:
        EVENTS.clear()
    return {"ok": True}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Unsupported format {ext or '?'}; use mp4, avi, mov, mkv or webm")
    now = time.time()
    for old in UPLOAD_DIR.glob("*"):
        try:
            if now - old.stat().st_mtime > 7200:
                old.unlink()
        except OSError:
            pass
    fid = uuid.uuid4().hex[:10]
    dest = UPLOAD_DIR / f"{fid}{ext}"
    size = 0
    with open(dest, "wb") as f:
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB")
            f.write(chunk)
    cap = cv2.VideoCapture(str(dest))
    ok = cap.isOpened() and cap.read()[0]
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if not ok:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "Could not decode this video")
    return {"id": fid, "fps": fps, "frames": frames, "mb": round(size / 1e6, 1)}
