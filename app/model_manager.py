"""Downloads, validates and loads all model weights. Every detector has a fallback,
so a dead download URL can never stop the app from booting."""
import logging
import os
import threading
import time
import urllib.request
from pathlib import Path

log = logging.getLogger("sentinel.models")

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models")).resolve()
SAMPLES_DIR = MODELS_DIR / "samples"

COCO_URLS = [
    "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt",
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
    "https://huggingface.co/Ultralytics/YOLOv8/resolve/main/yolov8n.pt",
]

# Community weights. These URLs are best-effort and may change; override them with the
# FIRE_MODEL_URL / WEAPON_MODEL_URL env vars (comma-separated), or commit your own
# weights as models/fire_smoke.pt and models/weapon.pt. Downloads are validated by class
# names and discarded if wrong, then the OpenCV / COCO fallbacks take over.
FIRE_URLS_DEFAULT = [
    "https://huggingface.co/SHOU-ZEN/yolov8n-fire-smoke/resolve/main/best.pt",
    "https://huggingface.co/rabahdev/fire-smoke-yolov8n/resolve/main/best.pt",
    "https://github.com/spacewalk01/yolov8-fire-detection/releases/download/v1.0/best.pt",
]
WEAPON_URLS_DEFAULT = [
    "https://huggingface.co/Subh775/Threat-Detection-YOLOv8n/resolve/main/best.pt",
    "https://huggingface.co/Subh775/Threat-Detection-YOLOv8n/resolve/main/weights/best.pt",
    "https://github.com/JoaoAssalim/Weapons-and-Knives-Detector-with-YOLOv8/releases/download/v1.0/best.pt",
]

FIRE_KEYS = ("fire", "flame", "smoke")
WEAPON_KEYS = ("gun", "pistol", "rifle", "knife", "weapon", "handgun", "firearm", "shotgun", "revolver")

COCO_KINDS = {0: ("person", "person"), 24: ("bag", "backpack"), 26: ("bag", "handbag"),
              28: ("bag", "suitcase"), 43: ("weapon", "knife")}


def _env_list(name, default):
    raw = os.getenv(name, "").strip()
    if raw:
        return [u.strip() for u in raw.split(",") if u.strip()]
    return list(default)


def download(url, dest: Path, min_bytes=100_000, timeout=45):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 sentinel-vision"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise IOError("downloaded file too small")
    tmp.replace(dest)
    return dest


class ModelManager:
    def __init__(self):
        self.coco = None
        self.fire = None
        self.weapon = None
        self.fire_map = {}
        self.weapon_map = {}
        self.sample_images = []
        self.info = {}
        self.phase = "starting"
        self.ready = False
        self.started = time.time()
        self.lock = threading.Lock()
        self.log_lines = []

    # ------------------------------------------------------------------ helpers
    def _note(self, msg):
        log.info(msg)
        self.log_lines.append(f"{time.strftime('%H:%M:%S')} {msg}")
        self.log_lines = self.log_lines[-60:]

    def _yolo(self, path):
        from ultralytics import YOLO
        return YOLO(str(path))

    def predict(self, model, frame, conf, classes=None):
        """Thread-safe inference. Returns [(cls_id, name, conf, (x1,y1,x2,y2))]."""
        with self.lock:
            res = model.predict(frame, imgsz=640, conf=float(conf), verbose=False,
                                device="cpu", classes=classes)[0]
        out = []
        if res.boxes is None or len(res.boxes) == 0:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        cf = res.boxes.conf.cpu().numpy()
        cl = res.boxes.cls.cpu().numpy().astype(int)
        for b, c, k in zip(xyxy, cf, cl):
            out.append((int(k), str(res.names.get(int(k), k)), float(c), tuple(float(v) for v in b)))
        return out

    # ------------------------------------------------------------------ loaders
    def _load_coco(self):
        path = MODELS_DIR / "yolov8n.pt"
        err = None
        if not path.exists():
            for url in COCO_URLS:
                try:
                    self._note(f"downloading yolov8n.pt from {url}")
                    download(url, path, min_bytes=1_000_000)
                    break
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"
                    self._note(f"  failed: {err}")
        try:
            self.coco = self._yolo(path)  # ultralytics auto-downloads to `path` if still missing
            self.info["coco"] = {"loaded": True, "path": str(path), "detail": "YOLOv8n COCO (person, bags, knife)"}
        except Exception as e:  # noqa: BLE001
            self.coco = None
            self.info["coco"] = {"loaded": False, "error": f"{type(e).__name__}: {e}",
                                 "fallback": "OpenCV fire/smoke only until yolov8n.pt is available"}
            self._note(f"COCO model unavailable: {e}")

    def _custom(self, key, filename, urls, keywords):
        path = MODELS_DIR / filename
        candidates = [path] if path.exists() else []
        tried = []
        for url in [None] + urls:
            if url is not None:
                try:
                    self._note(f"downloading {filename} from {url}")
                    download(url, path)
                    candidates = [path]
                except Exception as e:  # noqa: BLE001
                    tried.append(f"{url.split('/')[2]}: {type(e).__name__}")
                    continue
            for p in candidates:
                try:
                    model = self._yolo(p)
                    names = {int(i): str(n) for i, n in model.names.items()}
                    mapping = {i: n for i, n in names.items() if any(k in n.lower() for k in keywords)}
                    if mapping:
                        return model, p, mapping, names
                    self._note(f"{p.name}: classes {list(names.values())[:8]} do not match, discarding")
                except Exception as e:  # noqa: BLE001
                    self._note(f"{p.name}: cannot load ({type(e).__name__})")
                if url is not None:
                    p.unlink(missing_ok=True)
                candidates = []
        self.info[key] = {"loaded": False, "tried": tried}
        return None

    def _load_samples(self):
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        found = []
        try:
            import ultralytics
            pkg_assets = Path(ultralytics.__file__).parent / "assets"
            for name in ("bus.jpg", "zidane.jpg"):
                if (pkg_assets / name).exists():
                    found.append(pkg_assets / name)
        except Exception:  # noqa: BLE001
            pass
        if not found:
            for name in ("bus.jpg", "zidane.jpg"):
                dest = SAMPLES_DIR / name
                if not dest.exists():
                    try:
                        download(f"https://ultralytics.com/images/{name}", dest, min_bytes=10_000, timeout=20)
                    except Exception as e:  # noqa: BLE001
                        self._note(f"sample {name} unavailable: {e}")
                if dest.exists():
                    found.append(dest)
        self.sample_images = [str(p) for p in found]
        self.info["samples"] = {"count": len(found)}

    def load_all(self):
        try:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            self.phase = "loading person/bag/knife model"
            self._load_coco()

            self.phase = "loading fire/smoke model"
            r = self._custom("fire", "fire_smoke.pt", _env_list("FIRE_MODEL_URL", FIRE_URLS_DEFAULT), FIRE_KEYS)
            if r:
                self.fire, p, _, names = r
                self.fire_map = {i: ("smoke" if "smoke" in n.lower() else "fire")
                                 for i, n in names.items() if any(k in n.lower() for k in FIRE_KEYS)}
                self.info["fire"] = {"loaded": True, "path": str(p), "classes": list(names.values())}
            else:
                self.info["fire"].update({"fallback": "OpenCV HSV + flicker/motion fire & smoke detector"})

            self.phase = "loading weapon model"
            r = self._custom("weapon", "weapon.pt", _env_list("WEAPON_MODEL_URL", WEAPON_URLS_DEFAULT), WEAPON_KEYS)
            if r:
                self.weapon, p, mapping, names = r
                self.weapon_map = mapping
                self.info["weapon"] = {"loaded": True, "path": str(p), "classes": list(names.values())}
            else:
                self.info["weapon"].update({"fallback": "COCO 'knife' class only (no firearm model available)"})

            self.phase = "preparing demo samples"
            self._load_samples()

            self.phase = "warming up"
            import numpy as np
            blank = np.zeros((480, 640, 3), np.uint8)
            for m in (self.coco, self.fire, self.weapon):
                if m is not None:
                    try:
                        self.predict(m, blank, 0.5)
                    except Exception as e:  # noqa: BLE001
                        self._note(f"warm-up failed: {e}")
        except Exception as e:  # noqa: BLE001
            self._note(f"load_all error: {type(e).__name__}: {e}")
        finally:
            self.ready = True
            self.phase = "ready"
            self._note("model manager ready")

    def summary(self):
        return {"ready": self.ready, "phase": self.phase, "models": self.info, "log": self.log_lines[-15:]}
