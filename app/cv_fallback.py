"""Pure-OpenCV fire / smoke detector (colour + motion). Always available, no weights needed."""
import cv2
import numpy as np


class CVFireSmoke:
    def __init__(self):
        self.prev = None
        self.k3 = np.ones((3, 3), np.uint8)
        self.k5 = np.ones((5, 5), np.uint8)
        self.k9 = np.ones((9, 9), np.uint8)

    def reset(self):
        self.prev = None

    def detect(self, frame):
        h, w = frame.shape[:2]
        scale = 320.0 / w if w > 320 else 1.0
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        sh, sw = small.shape[:2]
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.prev is None or self.prev.shape != gray.shape:
            self.prev = gray
            return []
        diff = cv2.absdiff(gray, self.prev)
        self.prev = gray
        motion = (diff > 12).astype(np.uint8) * 255
        if cv2.countNonZero(motion) > 0.5 * sw * sh:
            return []  # whole-scene motion (camera pan / scene cut): ignore
        motion = cv2.dilate(motion, self.k5, iterations=2)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        b, g, r = cv2.split(small)
        area_total = float(sw * sh)
        out = []

        # ---- fire: saturated orange/yellow/red, bright, R>=G>B, and flickering
        fire = cv2.inRange(hsv, (0, 110, 170), (38, 255, 255))
        rule = ((r > 170) & (r >= g) & (g > b)).astype(np.uint8) * 255
        fire = cv2.bitwise_and(cv2.bitwise_and(fire, rule), motion)
        fire = cv2.morphologyEx(fire, cv2.MORPH_OPEN, self.k3)
        fire = cv2.morphologyEx(fire, cv2.MORPH_CLOSE, self.k9)
        out += self._boxes(fire, area_total, 0.002, "fire", 0.45, 6.0, 0.45, scale, w, h)

        # ---- smoke: low-saturation mid-grey, moving, large area
        smoke = cv2.inRange(hsv, (0, 0, 90), (180, 45, 215))
        smoke = cv2.bitwise_and(smoke, motion)
        smoke = cv2.morphologyEx(smoke, cv2.MORPH_OPEN, self.k5)
        smoke = cv2.morphologyEx(smoke, cv2.MORPH_CLOSE, self.k9)
        out += self._boxes(smoke, area_total, 0.02, "smoke", 0.30, 2.5, 0.40, scale, w, h)
        return out

    @staticmethod
    def _boxes(mask, area_total, min_ratio, kind, base, gain, cap, scale, w, h):
        res = []
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            ratio = cv2.contourArea(c) / area_total
            if ratio < min_ratio:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            conf = min(0.99, base + min(cap, ratio * gain))
            res.append({
                "kind": kind, "label": kind, "conf": float(conf), "source": "opencv",
                "box": (x / scale, y / scale, min(w, (x + bw) / scale), min(h, (y + bh) / scale)),
            })
        return res
