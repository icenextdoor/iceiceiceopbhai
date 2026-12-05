"""Built-in demo feeds. Fire and smoke are generated synthetically (no download, no codec
dependency); the people feeds pan over the real photos bundled with ultralytics."""
import math
import random

import cv2
import numpy as np

W, H, FPS = 640, 480, 15
SCENES = {
    "fire": {"title": "Fire", "seconds": 20},
    "smoke": {"title": "Smoke", "seconds": 20},
    "people": {"title": "People (real photos)", "seconds": 24},
    "mixed": {"title": "People + fire", "seconds": 24},
}


def _background():
    bg = np.zeros((H, W, 3), np.uint8)
    for y in range(H):
        v = 22 + int(20 * y / H)
        bg[y, :] = (v, v, v + 4)
    cv2.rectangle(bg, (40, 150), (230, H), (34, 34, 38), -1)
    cv2.rectangle(bg, (410, 110), (600, H), (30, 30, 34), -1)
    return bg


def draw_flame(img, cx, base, height, width, rng):
    layers = [((0, 60, 225), 1.0), ((0, 140, 255), 0.75), ((30, 215, 255), 0.45)]
    for color, k in layers:
        hh, ww = height * k, width * k
        j = lambda f: rng.uniform(-f, f) * ww  # noqa: E731
        pts = np.array([
            (cx - ww / 2, base), (cx - ww * 0.55 + j(0.15), base - hh * 0.35),
            (cx - ww * 0.30 + j(0.20), base - hh * 0.70), (cx + j(0.35), base - hh * rng.uniform(0.92, 1.08)),
            (cx + ww * 0.30 + j(0.20), base - hh * 0.68), (cx + ww * 0.55 + j(0.15), base - hh * 0.35),
            (cx + ww / 2, base)], np.int32)
        cv2.fillPoly(img, [pts], color)


def fire_frames(seconds):
    rng = random.Random(7)
    bg = _background()
    for i in range(seconds * FPS):
        f = bg.copy()
        glow = np.zeros_like(f)
        cv2.circle(glow, (330, 380), 170, (10, 40, 90), -1)
        f = cv2.add(f, cv2.GaussianBlur(glow, (101, 101), 0))
        draw_flame(f, 330, 420, 230 + rng.uniform(-18, 18), 120, rng)
        draw_flame(f, 270, 425, 150 + rng.uniform(-14, 14), 80, rng)
        draw_flame(f, 395, 425, 170 + rng.uniform(-14, 14), 90, rng)
        yield f


def smoke_frames(seconds):
    rng = random.Random(11)
    bg = _background()
    puffs = []
    for i in range(seconds * FPS):
        if i % 2 == 0:
            puffs.append({"x": 300 + rng.uniform(-30, 30), "y": 430.0, "r": 28.0, "g": rng.randint(125, 175),
                          "vx": rng.uniform(-1.5, 2.5), "vy": rng.uniform(-5.5, -3.5)})
        layer = np.zeros((H, W, 3), np.uint8)
        mask = np.zeros((H, W), np.uint8)
        for p in puffs:
            p["x"] += p["vx"] + rng.uniform(-1, 1)
            p["y"] += p["vy"]
            p["r"] += 1.6
            cv2.circle(layer, (int(p["x"]), int(p["y"])), int(p["r"]), (p["g"],) * 3, -1)
            cv2.circle(mask, (int(p["x"]), int(p["y"])), int(p["r"]), 255, -1)
        puffs = [p for p in puffs if p["y"] > -60]
        layer = cv2.GaussianBlur(layer, (21, 21), 0)
        alpha = (cv2.GaussianBlur(mask, (21, 21), 0).astype(np.float32) / 255.0 * 0.85)[..., None]
        f = (bg.astype(np.float32) * (1 - alpha) + layer.astype(np.float32) * alpha).astype(np.uint8)
        yield f


def _pan(img, t, seconds):
    ih, iw = img.shape[:2]
    zoom = 1.0 + 0.25 * (0.5 - 0.5 * math.cos(2 * math.pi * t / seconds))
    cw, ch = int(iw / zoom), int(ih / zoom)
    x0 = int((iw - cw) * (0.5 + 0.5 * math.sin(2 * math.pi * t / seconds)))
    y0 = int((ih - ch) * 0.5)
    crop = img[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)


def people_frames(seconds, images, with_fire=False):
    imgs = [cv2.imread(p) for p in images]
    imgs = [i for i in imgs if i is not None]
    rng = random.Random(3)
    for i in range(seconds * FPS):
        t = i / FPS
        if imgs:
            f = _pan(imgs[int(t // (seconds / len(imgs))) % len(imgs)], t % (seconds / len(imgs)), seconds / len(imgs))
        else:
            f = _background()
            cv2.putText(f, "sample photos unavailable", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        if with_fire and t > 5:
            draw_flame(f, 560, 470, 150 + rng.uniform(-12, 12), 80, rng)
            draw_flame(f, 520, 472, 100 + rng.uniform(-10, 10), 55, rng)
        yield f


def make_scene(name, sample_images):
    sec = SCENES[name]["seconds"]
    if name == "fire":
        return fire_frames(sec)
    if name == "smoke":
        return smoke_frames(sec)
    if name == "people":
        return people_frames(sec, sample_images)
    return people_frames(sec, sample_images, with_fire=True)
