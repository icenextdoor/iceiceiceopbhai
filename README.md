# Sentinel

Real-time fire, smoke, weapon, person/intrusion, fall and unattended-bag detection in the browser.
FastAPI + YOLOv8 (CPU) + OpenCV. Deploys to Railway from GitHub with no configuration.

## Why it stays smooth
- The camera (or video file) plays **locally** in your browser at its native frame rate.
- Only small JPEG frames (about 480 px wide) go to the server; only tiny JSON boxes come back.
  Boxes are drawn on a canvas on top of the local video and smoothed between updates.
- The server keeps **only the newest frame** per client. If inference is slower than the camera,
  frames are dropped instead of piling up, so latency does not grow.
- Inference runs in worker threads, never on the async event loop, so WebSockets never stall.
- The browser adapts frame size (320 to 640 px) to the measured round-trip time.

## What it detects
| Detector | How |
|---|---|
| People + tracking IDs | YOLOv8n (COCO), own IoU tracker |
| Intrusion | Drag a rectangle on the video; alert when a person's feet enter it |
| Fall | Standing then lying box shape change, sustained 0.5 s |
| Rapid movement | Speed above 2.2 body-heights per second |
| Unattended bag | Backpack/handbag/suitcase, no person nearby and stationary for N seconds |
| Fire / smoke | Fire-model weights if available, plus an OpenCV colour and flicker detector that is always on |
| Weapons | Firearm model if available, plus COCO `knife` |

**Firearms:** COCO has no gun class, so firearm detection needs a weapons model. The app tries
several community URLs at startup and validates them, but those URLs are not guaranteed to exist.
For a dependable firearm detector, put your own YOLOv8 weights at `models/weapon.pt` (and optionally
`models/fire_smoke.pt`) and commit them, or set `WEAPON_MODEL_URL` / `FIRE_MODEL_URL`
(comma-separated direct download links) in Railway variables. Class names must contain
gun/pistol/rifle/knife/weapon (or fire/smoke/flame). Anything else is discarded.

## Run locally
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    pip uninstall -y opencv-python && pip install --force-reinstall --no-deps opencv-python-headless==4.10.0.84
    python entrypoint.py        # http://localhost:8080

Browsers only allow the camera on `https://` or `localhost`. Railway provides HTTPS.

## Endpoints
`GET /` UI · `GET /health` boot status, models, last self-test · `POST /api/selftest` ·
`GET|DELETE /api/events` · `POST /api/upload` · `WS /ws/live` · `WS /ws/stream`

## Environment variables (all optional)
`FIRE_MODEL_URL`, `WEAPON_MODEL_URL`, `MAX_UPLOAD_MB` (300), `MODELS_DIR`, `UPLOAD_DIR`.
