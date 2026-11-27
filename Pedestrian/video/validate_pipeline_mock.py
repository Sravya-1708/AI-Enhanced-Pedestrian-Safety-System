"""
Validates the FULL pipeline (detection interface -> tracker -> overlay ->
video write) using a mock detector that knows the exact positions used in
make_synthetic_video.py. This stands in for "YOLO successfully detected
these pedestrians" so you can see tracking + ID persistence + video output
working correctly, decoupled from whether HOG can see synthetic silhouettes.

Swap this mock for HOGBackend or YOLOBackend and nothing else in the
pipeline changes -- that's the point of the swappable-backend design.
"""

import cv2
import numpy as np

from centroid_tracker import CentroidTracker
from video_pipeline import color_for_id

W, H, FPS, SECONDS = 640, 400, 24, 4
N_FRAMES = FPS * SECONDS

rng = np.random.default_rng(3)  # same seed as make_synthetic_video.py
n_people = 3
starts = rng.uniform(-60, W + 60, n_people)
speeds = rng.uniform(1.5, 3.5, n_people) * rng.choice([-1, 1], n_people)
heights = rng.integers(120, 170, n_people)
lane_y = rng.integers(H - 260, H - 110, n_people)


class MockGroundTruthDetector:
    """Same .detect(frame) interface as HOGBackend/YOLOBackend."""
    name = "Mock-GT (pipeline validation)"

    def detect_at_frame(self, frame_idx):
        boxes = []
        for p in range(n_people):
            cx = int(starts[p] + speeds[p] * frame_idx)
            base_y = int(lane_y[p])
            hgt = int(heights[p])
            wid = int(hgt * 0.35)
            x, y = cx - wid // 2, base_y + 20 - wid // 3
            w, h = wid, hgt - (20 - wid // 3)
            if -w < x < W and -h < y < H:  # only "detect" if roughly in frame
                boxes.append((x, y, w, h))
        return boxes


def main():
    cap = cv2.VideoCapture("/home/claude/proj/video/synthetic_street.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter("/home/claude/proj/video/annotated_pipeline_demo.mp4", fourcc, FPS, (W, H))

    tracker = CentroidTracker(max_disappeared=15, max_distance=90)
    detector = MockGroundTruthDetector()

    frame_idx = 0
    total_dets = 0
    unique_ids = set()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        detections = detector.detect_at_frame(frame_idx)
        total_dets += len(detections)
        tracked = tracker.update(detections)
        unique_ids.update(tracked.keys())

        for object_id, (x, y, bw, bh) in tracked.items():
            color = color_for_id(object_id)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
            cv2.putText(frame, f"ID {object_id}", (x, max(0, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.putText(frame, f"{detector.name} | frame {frame_idx} | {len(detections)} det",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    print(f"Frames processed: {frame_idx}")
    print(f"Total detections: {total_dets}")
    print(f"Unique tracked IDs: {len(unique_ids)} (expected {n_people})")
    print("Saved: annotated_pipeline_demo.mp4")


if __name__ == "__main__":
    main()
