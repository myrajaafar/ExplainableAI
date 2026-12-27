#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Assemble the captured demo frames into demo/demo_video.mp4.

Picks the 12 most recent browser screenshots (capture order = mtime),
holds each for its real elapsed time (clamped to 1-4 s so the CPU
inference wait stays watchable), and joins them with a 0.4 s crossfade.

Usage:  venv-test\\Scripts\\python.exe demo\\make_video.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SHOT_ROOT = (Path.home() / ".cache/opencode/browser-exports/"
             "1a757252880c3568cdec729f41485b0c85ca76812562a276ede2cbc3e4ec5fe3")
OUT = Path(__file__).resolve().parent / "demo_video.mp4"
N_FRAMES = 12

FPS = 30
XFADE = 0.4          # seconds
MIN_HOLD, MAX_HOLD = 1.0, 4.0
FIRST_HOLD, LAST_HOLD = 2.5, 3.0


def collect():
    shots = [p for p in SHOT_ROOT.glob("*/0/screenshot.jpeg")]
    shots.sort(key=lambda p: p.stat().st_mtime)
    if len(shots) < N_FRAMES:
        sys.exit(f"only {len(shots)} screenshots found, need {N_FRAMES}")
    return shots[-N_FRAMES:]


def main():
    paths = collect()
    imgs = [cv2.imread(str(p)) for p in paths]
    for p, im in zip(paths, imgs):
        if im is None:
            sys.exit(f"cannot read {p}")
    times = [p.stat().st_mtime * 1000 for p in paths]

    # normalize size to first frame
    h, w = imgs[0].shape[:2]
    imgs = [cv2.resize(im, (w, h)) if im.shape[:2] != (h, w) else im
            for im in imgs]

    # durations from real timestamps, clamped
    durs = []
    for i in range(len(imgs)):
        if i == 0:
            d = FIRST_HOLD
        elif i == len(imgs) - 1:
            d = LAST_HOLD
        else:
            d = (times[i + 1] - times[i]) / 1000.0
        durs.append(float(np.clip(d, MIN_HOLD, MAX_HOLD)))
    total = sum(durs)
    print(f"video: {len(imgs)} frames, {total:.1f}s, {w}x{h} @ {FPS}fps")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(OUT), fourcc, FPS, (w, h))
    if not out.isOpened():
        sys.exit("VideoWriter failed to open")

    xf = int(XFADE * FPS)

    def write_hold(im, n):
        for _ in range(n):
            out.write(im)

    def write_xfade(a, b, n):
        for i in range(n):
            alpha = (i + 1) / (n + 1)
            out.write(cv2.addWeighted(a, 1 - alpha, b, alpha, 0))

    for i, im in enumerate(imgs):
        n_hold = max(1, int(durs[i] * FPS) - (xf if i < len(imgs) - 1 else 0))
        write_hold(im, n_hold)
        if i < len(imgs) - 1:
            write_xfade(im, imgs[i + 1], xf)

    out.release()
    print(f"wrote {OUT}  ({OUT.stat().st_size / 1e6:.1f} MB, {total:.1f}s)")


if __name__ == "__main__":
    main()
