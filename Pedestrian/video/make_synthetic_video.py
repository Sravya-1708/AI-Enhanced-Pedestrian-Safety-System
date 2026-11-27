"""Generates a short synthetic street-scene video with moving silhouettes,
purely so video_pipeline.py can be exercised end-to-end (frame reading,
detection call, tracking, overlay, video writing) without needing a real
camera or internet access. Swap in a real video file for actual results."""

import cv2
import numpy as np

W, H, FPS, SECONDS = 640, 400, 24, 4
N_FRAMES = FPS * SECONDS

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("/home/claude/proj/video/synthetic_street.mp4", fourcc, FPS, (W, H))

rng = np.random.default_rng(3)
n_people = 3
starts = rng.uniform(-60, W + 60, n_people)
speeds = rng.uniform(1.5, 3.5, n_people) * rng.choice([-1, 1], n_people)
heights = rng.integers(120, 170, n_people)
lane_y = rng.integers(H - 260, H - 110, n_people)
colors = [(90, 40, 90), (40, 40, 120), (100, 30, 40)]

for f in range(N_FRAMES):
    frame = np.full((H, W, 3), (200, 200, 195), dtype=np.uint8)
    cv2.rectangle(frame, (0, H - 90), (W, H), (120, 120, 120), -1)
    for i in range(4):
        x = int(i * W / 4)
        cv2.line(frame, (x, H - 45), (x + 40, H - 45), (255, 255, 255), 4)

    for p in range(n_people):
        cx = int(starts[p] + speeds[p] * f)
        base_y = int(lane_y[p])
        hgt = int(heights[p])
        wid = int(hgt * 0.35)
        color = colors[p % len(colors)]
        cv2.ellipse(frame, (cx, base_y + 20), (wid // 3, wid // 3), 0, 0, 360, color, -1)
        cv2.rectangle(frame, (cx - wid // 2, base_y + 35), (cx + wid // 2, base_y + hgt), color, -1)

    out.write(frame)

out.release()
print(f"Wrote {N_FRAMES} frames to synthetic_street.mp4")
