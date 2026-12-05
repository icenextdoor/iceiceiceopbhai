"""Self-test: exercises every detector with synthetic or bundled inputs."""
import itertools

import cv2
import numpy as np

from . import demo
from .pipeline import Pipeline

REQUIRED_ROUTES = ["/", "/health", "/api/config", "/api/upload", "/api/events", "/api/selftest",
                   "/ws/live", "/ws/stream"]


def _person(box, conf=0.9):
    return {"kind": "person", "label": "person", "conf": conf, "box": box}


def _only(**kw):
    base = {"fire_smoke": False, "weapon": False, "person": False, "fall": False, "bag": False,
            "zone": None}
    base.update(kw)
    return base


def run_selftest(manager, app=None):
    results = []

    def add(name, status, detail):
        results.append({"name": name, "status": status, "detail": detail})

    def guard(name, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            add(name, "fail", f"{type(e).__name__}: {e}")

    def t_opencv():
        img = np.zeros((48, 64, 3), np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        cv2.cvtColor(dec, cv2.COLOR_BGR2HSV)
        assert ok and dec.shape == img.shape
        add("OpenCV", "pass", f"cv2 {cv2.__version__}, JPEG codec + HSV OK")

    def t_models():
        info = manager.info
        parts = []
        for k in ("coco", "fire", "weapon"):
            i = info.get(k, {})
            parts.append(f"{k}: {'ML loaded' if i.get('loaded') else 'fallback (' + i.get('fallback', 'n/a') + ')'}")
        status = "pass" if info.get("coco", {}).get("loaded") else "warn"
        add("Model weights", status, "; ".join(parts))

    def run_scene(name, kind, frames_n):
        pipe = Pipeline(manager)
        gen = demo.make_scene(name, manager.sample_images)
        hits = 0
        for i, frame in enumerate(itertools.islice(gen, frames_n)):
            r = pipe.analyze(frame, pipe._infer(frame, _only(fire_smoke=True, fire_conf=0.4)),
                             _only(fire_smoke=True, fire_conf=0.4), i / demo.FPS)
            if any(d["kind"] == kind for d in r["detections"]):
                hits += 1
        return hits

    def t_fire():
        hits = run_scene("fire", "fire", 45)
        add("Fire detection", "pass" if hits else "fail", f"synthetic fire feed flagged in {hits}/45 frames")

    def t_smoke():
        hits = run_scene("smoke", "smoke", 60)
        add("Smoke detection", "pass" if hits else "fail", f"synthetic smoke feed flagged in {hits}/60 frames")

    def t_person():
        if manager.coco is None:
            add("Person detection", "skip", "YOLOv8n weights not loaded")
            return
        if not manager.sample_images:
            add("Person detection", "skip", "no sample image available")
            return
        pipe = Pipeline(manager)
        img = cv2.imread(manager.sample_images[0])
        s = _only(person=True, person_conf=0.4)
        r = pipe.process(img, s, 0.0)
        n = sum(1 for d in r["detections"] if d["kind"] == "person")
        add("Person detection + tracking IDs", "pass" if n else "fail",
            f"{n} people found in sample photo, IDs {[d['id'] for d in r['detections'] if d['kind'] == 'person']}")

    def t_weapon():
        pipe = Pipeline(manager)
        pipe.process(np.zeros((480, 640, 3), np.uint8), _only(weapon=True), 0.0)
        custom = "firearm model loaded" if manager.weapon is not None else "no firearm model (knife via COCO only)"
        coco = "COCO knife class active" if manager.coco is not None else "COCO unavailable"
        add("Weapon pipeline", "pass" if (manager.coco or manager.weapon) else "warn", f"{coco}; {custom}")

    def t_intrusion():
        pipe = Pipeline(manager)
        frame = np.zeros((300, 400, 3), np.uint8)
        r = pipe.analyze(frame, [_person((100, 50, 160, 250))], _only(person=True, zone=[0, 0, 1, 1]), 0.0)
        ok = any(a["type"] == "intrusion" for a in r["alerts"])
        add("Intrusion alert", "pass" if ok else "fail", "person inside zone raised intrusion alert" if ok else "no alert")

    def t_fall():
        pipe = Pipeline(manager)
        frame = np.zeros((300, 400, 3), np.uint8)
        s = _only(person=True, fall=True)
        fired, t = False, 0.0
        while t < 2.0:
            pipe.analyze(frame, [_person((100, 50, 160, 250))], s, t)
            t += 0.1
        while t < 3.6:
            r = pipe.analyze(frame, [_person((60, 200, 260, 250))], s, t)
            fired = fired or any(a["type"] == "fall" for a in r["alerts"])
            t += 0.1
        add("Fall detection", "pass" if fired else "fail", "standing -> lying sequence raised fall alert" if fired else "no alert")

    def t_bag():
        pipe = Pipeline(manager)
        frame = np.zeros((300, 400, 3), np.uint8)
        s = _only(bag=True, bag_seconds=5)
        fired, t = False, 0.0
        while t <= 7.0:
            r = pipe.analyze(frame, [{"kind": "bag", "label": "backpack", "conf": 0.8, "box": (200, 200, 260, 270)}], s, t)
            fired = fired or any(a["type"] == "bag" for a in r["alerts"])
            t += 0.5
        add("Unattended bag", "pass" if fired else "fail", "bag left alone 5 s raised alert" if fired else "no alert")

    def t_routes():
        if app is None:
            add("Routes", "skip", "app not provided")
            return
        paths = {getattr(r, "path", "") for r in app.routes}
        missing = [p for p in REQUIRED_ROUTES if p not in paths]
        add("Routes", "pass" if not missing else "fail", "all routes registered" if not missing else f"missing {missing}")

    for name, fn in (("OpenCV", t_opencv), ("Model weights", t_models), ("Fire detection", t_fire),
                     ("Smoke detection", t_smoke), ("Person detection", t_person), ("Weapon pipeline", t_weapon),
                     ("Intrusion alert", t_intrusion), ("Fall detection", t_fall), ("Unattended bag", t_bag),
                     ("Routes", t_routes)):
        guard(name, fn)
    failed = [r for r in results if r["status"] == "fail"]
    return {"overall": "fail" if failed else "pass", "passed": sum(r["status"] == "pass" for r in results),
            "failed": len(failed), "results": results}
