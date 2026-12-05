"""Lightweight IoU + centroid tracker (no external dependencies such as `lap`)."""
import math
from collections import deque


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


class Track:
    def __init__(self, tid, det, now):
        self.id = tid
        self.kind = det["kind"]
        self.label = det.get("label", self.kind)
        self.conf = float(det["conf"])
        self.box = tuple(float(v) for v in det["box"])
        self.first_seen = now
        self.last_seen = now
        self.hits = 1
        self.history = deque(maxlen=240)  # (t, cx, cy, w, h)
        self.state = {}
        self.anchor = self.center
        self.still_since = now
        self._push(now)

    @property
    def w(self):
        return max(1.0, self.box[2] - self.box[0])

    @property
    def h(self):
        return max(1.0, self.box[3] - self.box[1])

    @property
    def center(self):
        return ((self.box[0] + self.box[2]) / 2.0, (self.box[1] + self.box[3]) / 2.0)

    @property
    def age(self):
        return self.last_seen - self.first_seen

    def _push(self, now):
        cx, cy = self.center
        self.history.append((now, cx, cy, self.w, self.h))

    def update(self, det, now):
        self.box = tuple(float(v) for v in det["box"])
        self.conf = float(det["conf"])
        self.label = det.get("label", self.label)
        self.last_seen = now
        self.hits += 1
        cx, cy = self.center
        if math.hypot(cx - self.anchor[0], cy - self.anchor[1]) > 0.35 * max(self.w, self.h) + 5:
            self.anchor = (cx, cy)
            self.still_since = now
        self._push(now)


class IoUTracker:
    def __init__(self, iou_thr=0.3, center_thr=0.6, max_age=1.5):
        self.iou_thr = iou_thr
        self.center_thr = center_thr
        self.max_age = max_age
        self.tracks = {}
        self._next = 1

    def update(self, dets, now):
        """Match detections (dicts with kind/label/conf/box) to tracks.
        Returns the tracks that were matched or created in this update."""
        for tid in [i for i, t in self.tracks.items() if now - t.last_seen > self.max_age]:
            del self.tracks[tid]

        cands = []
        existing = list(self.tracks.values())
        for di, d in enumerate(dets):
            for t in existing:
                if t.kind != d["kind"]:
                    continue
                score = iou(t.box, d["box"])
                if score < self.iou_thr:
                    dcx = (d["box"][0] + d["box"][2]) / 2.0
                    dcy = (d["box"][1] + d["box"][3]) / 2.0
                    dist = math.hypot(dcx - t.center[0], dcy - t.center[1]) / max(t.w, t.h)
                    if dist >= self.center_thr:
                        continue
                    score = 0.2 * (1.0 - dist / self.center_thr) + 0.001
                cands.append((score, di, t.id))
        cands.sort(reverse=True)

        used_d, used_t, active = set(), set(), []
        for _, di, tid in cands:
            if di in used_d or tid in used_t:
                continue
            used_d.add(di)
            used_t.add(tid)
            t = self.tracks[tid]
            t.update(dets[di], now)
            active.append(t)
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            t = Track(self._next, d, now)
            self._next += 1
            self.tracks[t.id] = t
            active.append(t)
        return active
