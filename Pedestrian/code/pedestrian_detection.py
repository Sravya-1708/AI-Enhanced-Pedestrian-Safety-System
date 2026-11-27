"""
Module 1: Real-Time Pedestrian Detection
-----------------------------------------
Review-1 prototype.

This script demonstrates the detection pipeline end-to-end using OpenCV's
built-in HOG + SVM person detector, which runs fully offline with no extra
downloads. It is intended as a working proof-of-concept for the review.

UPGRADE PATH (documented in the report, Section 6):
For later reviews, swap `HOGPedestrianDetector` for a YOLOv8 model using the
`ultralytics` package. The class interface (`detect(frame) -> list[Detection]`)
is kept identical so the rest of the pipeline (tracking, prediction, V2I)
does not need to change. See `yolo_detector_stub.py` for the drop-in version.

Usage:
    python pedestrian_detection.py --input path/to/video_or_image --output out.jpg
    python pedestrian_detection.py --demo        # runs on a generated test scene
"""

import argparse
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    confidence: float
    label: str = "pedestrian"

    @property
    def center(self):
        return (self.x + self.w // 2, self.y + self.h // 2)


class HOGPedestrianDetector:
    """Offline pedestrian detector (HOG feature descriptor + linear SVM)."""

    def __init__(self, hit_threshold: float = 0.0):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.hit_threshold = hit_threshold

    def detect(self, frame: np.ndarray) -> list[Detection]:
        rects, weights = self.hog.detectMultiScale(
            frame,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.05,
            hitThreshold=self.hit_threshold,
        )
        detections = []
        for (x, y, w, h), conf in zip(rects, weights):
            detections.append(Detection(int(x), int(y), int(w), int(h), float(conf)))
        return detections


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    out = frame.copy()
    for d in detections:
        cv2.rectangle(out, (d.x, d.y), (d.x + d.w, d.y + d.h), (0, 200, 0), 2)
        cv2.putText(out, f"{d.label} {d.confidence:.2f}", (d.x, max(0, d.y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2)
    return out


def make_demo_scene(width=640, height=400, n_people=3, seed=7) -> np.ndarray:
    """Generates a synthetic street scene with simple human-like silhouettes,
    used only to prove the pipeline runs end-to-end without a camera/dataset."""
    rng = np.random.default_rng(seed)
    scene = np.full((height, width, 3), (200, 200, 195), dtype=np.uint8)
    cv2.rectangle(scene, (0, height - 90), (width, height), (120, 120, 120), -1)  # road
    for i in range(4):
        x = int(i * width / 4)
        cv2.line(scene, (x, height - 45), (x + 40, height - 45), (255, 255, 255), 4)
    for _ in range(n_people):
        cx = int(rng.uniform(60, width - 60))
        base_y = int(rng.uniform(height - 260, height - 100))
        h = int(rng.uniform(120, 170))
        w = int(h * 0.35)
        color = tuple(int(c) for c in rng.integers(30, 90, size=3))
        cv2.ellipse(scene, (cx, base_y + 20), (w // 3, w // 3), 0, 0, 360, color, -1)  # head
        cv2.rectangle(scene, (cx - w // 2, base_y + 35), (cx + w // 2, base_y + h), color, -1)  # body
    return scene


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, help="Path to an image file")
    parser.add_argument("--output", type=str, default="detection_output.jpg")
    parser.add_argument("--demo", action="store_true", help="Run on a generated test scene")
    args = parser.parse_args()

    detector = HOGPedestrianDetector()

    if args.demo or not args.input:
        frame = make_demo_scene()
        source = "synthetic demo scene"
    else:
        frame = cv2.imread(args.input)
        if frame is None:
            raise SystemExit(f"Could not read image: {args.input}")
        source = args.input

    t0 = time.time()
    detections = detector.detect(frame)
    latency_ms = (time.time() - t0) * 1000

    print(f"Source: {source}")
    print(f"Detections: {len(detections)} | Inference time: {latency_ms:.1f} ms")
    for i, d in enumerate(detections):
        print(f"  [{i}] bbox=({d.x},{d.y},{d.w},{d.h}) conf={d.confidence:.2f} center={d.center}")

    output = draw_detections(frame, detections)
    cv2.imwrite(args.output, output)
    print(f"Saved annotated frame to {args.output}")


if __name__ == "__main__":
    main()
