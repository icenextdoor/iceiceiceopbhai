"""Unified multi-threat detection pipeline. One instance per session (own trackers/timers).
Returns normalised boxes only; all drawing happens in the browser, so the server never
re-encodes video for live sources."""
import math
import time

from .cv_fallback import CVFireSmoke
from .model_manager import COCO_KINDS
from .tracking import IoUTracker, iou

DEFAULTS = {
    "fire_smoke": True, "weapon": True, "person": True, "fall": True, "bag": True,
    "fire_conf": 0.40, "weapon_conf": 0.40, "person_conf": 0.40,
    "zone": None,            # [x1, y1, x2, y2] normalised, or None
    "bag_seconds": 8,
}
ALERT_LABELS = {"fire": "FIRE", "smoke": "SMOKE", "weapon": "WEAPON", "intrusion": "INTRUSION",
                "fall": "FALL", "bag": "UNATTENDED BAG", "anomaly": "ANOMALY"}


def sanitize(settings):
    out = dict(DEFAULTS)
    for k, v in (settings or {}).items():
        if k not in DEFAULTS:
            continue
        try:
            d = DEFAULTS[k]
            if k == "zone":
                if v is None:
                    out[k] = None
                else:
                    x1, y1, x2, y2 = [min(1.0, max(0.0, float(n))) for n in v]
                    x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
                    out[k] = [x1, y1, x2, y2] if (x2 - x1) * (y2 - y1) > 0.005 else None
            elif isinstance(d, bool):
                out[k] = bool(v)
            elif isinstance(d, float):
                out[k] = min(0.95, max(0.05, float(v)))
            elif isinstance(d, int):
                out[k] = int(min(60, max(2, int(v))))
        except (TypeError, ValueError):
            pass
    return out


def _dist_to_box(px, py, box):
    dx = max(box[0] - px, 0, px - box[2])
    dy = max(box[1] - py, 0, py - box[3])
    return math.hypot(dx, dy)


class Pipeline:
    EVENT_COOLDOWN = 5.0
    HOLD = 1.5
    CACHE_TTL = 0.8

    def __init__(self, manager):
        self.m = manager
        self.person_tracker = IoUTracker(max_age=1.5, center_thr=0.7)
        self.bag_tracker = IoUTracker(max_age=4.0, center_thr=0.4)
        self.cv = CVFireSmoke()
        self.last_event = {}
        self.active_until = {}
        self.n = 0
        self._cache = {}

    def reset(self):
        self.__init__(self.m)

    # ------------------------------------------------------------------ inference
    def process(self, frame, settings, now=None):
        now = time.monotonic() if now is None else now
        s = sanitize(settings)
        t0 = time.perf_counter()
        raw = self._infer(frame, s, now)
        result = self.analyze(frame, raw, s, now)
        result["infer_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return result

    def _staggered(self, key, phase, now, fn):
        """Run heavy secondary models every 2nd frame; reuse the last result in between."""
        if self.n % 2 == phase or key not in self._cache:
            self._cache[key] = (now, fn())
        t, val = self._cache[key]
        return val if now - t <= self.CACHE_TTL else []

    def _infer(self, frame, s, now=None):
        now = time.monotonic() if now is None else now
        self.n += 1
        raw, m = [], self.m
        coco, fire, weapon = m.coco, m.fire, m.weapon
        need_people = s["person"] or s["fall"] or s["bag"] or s["zone"] is not None
        if coco is not None and (need_people or s["weapon"]):
            confs = ([s["person_conf"]] if need_people else []) + ([s["weapon_conf"]] if s["weapon"] else [])
            classes = ([0, 24, 26, 28] if need_people else []) + ([43] if s["weapon"] else [])
            for cid, _, conf, box in m.predict(coco, frame, min(confs), classes):
                if cid not in COCO_KINDS:
                    continue
                kind, label = COCO_KINDS[cid]
                need = s["weapon_conf"] if kind == "weapon" else s["person_conf"]
                if conf >= need:
                    raw.append({"kind": kind, "label": label, "conf": conf, "box": box})

        if s["weapon"] and weapon is not None:
            def run_weapon():
                return [{"kind": "weapon", "label": n, "conf": c, "box": b}
                        for _, n, c, b in m.predict(weapon, frame, s["weapon_conf"], list(m.weapon_map))
                        if c >= s["weapon_conf"]]
            for d in self._staggered("weapon", 1, now, run_weapon):
                if not any(o["kind"] == "weapon" and iou(o["box"], d["box"]) > 0.4 for o in raw):
                    raw.append(d)

        if s["fire_smoke"]:
            ml = []
            if fire is not None:
                def run_fire():
                    return [{"kind": m.fire_map[cid], "label": m.fire_map[cid], "conf": c, "box": b}
                            for cid, _, c, b in m.predict(fire, frame, s["fire_conf"], list(m.fire_map))
                            if c >= s["fire_conf"]]
                ml = self._staggered("fire", 0, now, run_fire)
            raw += ml
            for d in self.cv.detect(frame):
                if d["conf"] >= s["fire_conf"] and not any(
                        o["kind"] == d["kind"] and iou(o["box"], d["box"]) > 0.3 for o in ml):
                    raw.append(d)
        else:
            self.cv.reset()
        return raw

    # ------------------------------------------------------------------ analysis
    def analyze(self, frame, raw, s, now):
        h, w = frame.shape[:2]

        def nb(box):
            return [round(max(0.0, min(1.0, box[0] / w)), 4), round(max(0.0, min(1.0, box[1] / h)), 4),
                    round(max(0.0, min(1.0, box[2] / w)), 4), round(max(0.0, min(1.0, box[3] / h)), 4)]

        alerts, dets = [], []
        need_people = s["person"] or s["fall"] or s["bag"] or s["zone"] is not None
        people = [d for d in raw if d["kind"] == "person"] if need_people else []
        ptracks = self.person_tracker.update(people, now)
        for t in ptracks:
            if s["person"]:
                dets.append({"kind": "person", "label": "person", "conf": round(t.conf, 3), "id": t.id,
                             "box": nb(t.box)})

        zone = s["zone"]
        if zone is not None:
            for t in ptracks:
                fx, fy = (t.box[0] + t.box[2]) / 2.0 / w, t.box[3] / h
                if zone[0] <= fx <= zone[2] and zone[1] <= fy <= zone[3]:
                    alerts.append({"type": "intrusion", "label": f"Person #{t.id} in restricted zone",
                                   "conf": t.conf, "box": nb(t.box)})

        if s["fall"]:
            for t in ptracks:
                a = self._fall_anomaly(t, now)
                if a:
                    alerts.append({"type": a[0], "label": f"{a[1]} (#{t.id})", "conf": t.conf, "box": nb(t.box)})

        bags = [d for d in raw if d["kind"] == "bag"] if s["bag"] else []
        btracks = self.bag_tracker.update(bags, now)
        if s["bag"]:
            for t in btracks:
                owner = False
                reach = 1.5 * max(t.w, t.h)
                cx, cy = t.center
                for p in self.person_tracker.tracks.values():
                    if now - p.last_seen <= 0.5 and _dist_to_box(cx, cy, p.box) <= reach:
                        owner = True
                        break
                if owner:
                    t.state["alone_since"] = None
                elif t.state.get("alone_since") is None:
                    t.state["alone_since"] = now
                det = {"kind": "bag", "label": t.label, "conf": round(t.conf, 3), "id": t.id, "box": nb(t.box)}
                since = t.state.get("alone_since")
                if since is not None:
                    waited = now - max(since, t.still_since)
                    if waited >= s["bag_seconds"]:
                        alerts.append({"type": "bag", "label": f"Unattended {t.label} #{t.id} ({int(waited)}s)",
                                       "conf": t.conf, "box": nb(t.box)})
                    elif waited >= 1:
                        det["note"] = f"alone {int(waited)}s"
                dets.append(det)

        for d in raw:
            if d["kind"] in ("weapon", "fire", "smoke"):
                dets.append({"kind": d["kind"], "label": d["label"], "conf": round(d["conf"], 3), "box": nb(d["box"])})
                alerts.append({"type": d["kind"], "label": d["label"], "conf": d["conf"], "box": nb(d["box"])})

        events = []
        for typ in {a["type"] for a in alerts}:
            self.active_until[typ] = now + self.HOLD
            if now - self.last_event.get(typ, float("-inf")) >= self.EVENT_COOLDOWN:
                self.last_event[typ] = now
                best = max((a for a in alerts if a["type"] == typ), key=lambda a: a["conf"])
                events.append({"type": typ, "title": ALERT_LABELS[typ], "label": best["label"],
                               "conf": round(float(best["conf"]), 3)})
        active = sorted(t for t, u in self.active_until.items() if u > now)
        return {"detections": dets, "active": active, "events": events,
                "alerts": [{"type": a["type"], "label": a["label"], "conf": round(float(a["conf"]), 3),
                            "box": a["box"]} for a in alerts]}

    def _fall_anomaly(self, t, now):
        st = t.state
        x1, y1, x2, y2 = t.box
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        ar = bw / bh
        recent = [e for e in t.history if now - e[0] <= 2.0]
        standing_h = max((e[4] for e in recent if e[3] / e[4] < 0.9), default=0.0)
        candidate = ar > 1.25 and standing_h > 0 and bh < 0.75 * standing_h
        if candidate:
            st.setdefault("fall_since", now)
            if now - st["fall_since"] >= 0.5:
                st["fallen"] = True
        else:
            st.pop("fall_since", None)
        if st.get("fallen"):
            if ar > 1.0:
                return ("fall", "Fall detected")
            st["fallen"] = False

        past = [e for e in t.history if 0.3 <= now - e[0] <= 1.0]
        if past and t.age > 0.5:
            e = past[0]
            dt = max(0.1, now - e[0])
            speed = math.hypot(t.center[0] - e[1], t.center[1] - e[2]) / max(bh, e[4]) / dt
            if speed > 2.2:
                st.setdefault("fast_since", now)
                if now - st["fast_since"] >= 0.4:
                    return ("anomaly", "Rapid movement")
            else:
                st.pop("fast_since", None)
        return None
