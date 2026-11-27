"""
Upgrade path for Module 1 (see pedestrian_detection.py).

This is the planned Review-2/3 replacement for HOGPedestrianDetector, using
YOLOv8 (ultralytics) for higher accuracy and real-time performance on video.
It is NOT run in this environment (no internet access to pip-install
`ultralytics` or download pretrained weights here) — install and run it on
your own machine or Colab where internet access is available:

    pip install ultralytics
    python yolo_detector_stub.py --input video.mp4 --output out.mp4

The class keeps the same interface as HOGPedestrianDetector
(`detect(frame) -> list[Detection]`) so it drops into the same pipeline
(tracking -> prediction -> V2I fusion) without changing any other module.
"""

import argparse
from dataclasses import dataclass

import cv2

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # install with: pip install ultralytics


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    confidence: float
    label: str = "pedestrian"


class YOLOPedestrianDetector:
    # COCO class 0 = "person"
    PERSON_CLASS_ID = 0

    def __init__(self, model_name: str = "yolov8n.pt", conf_threshold: float = 0.4):
        if YOLO is None:
            raise ImportError("Run `pip install ultralytics` to use this detector.")
        self.model = YOLO(model_name)  # auto-downloads weights on first run (needs internet)
        self.conf_threshold = conf_threshold

    def detect(self, frame) -> list[Detection]:
        results = self.model(frame, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id != self.PERSON_CLASS_ID or conf < self.conf_threshold:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(Detection(int(x1), int(y1), int(x2 - x1), int(y2 - y1), conf))
        return detections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to a video file")
    parser.add_argument("--output", default="yolo_output.mp4")
    parser.add_argument("--model", default="yolov8n.pt", help="yolov8n/s/m/l/x.pt")
    args = parser.parse_args()

    detector = YOLOPedestrianDetector(model_name=args.model)
    cap = cv2.VideoCapture(args.input)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(args.output, fourcc, fps, (w, h))

    frame_count, total_dets = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = detector.detect(frame)
        total_dets += len(dets)
        for d in dets:
            cv2.rectangle(frame, (d.x, d.y), (d.x + d.w, d.y + d.h), (0, 200, 0), 2)
            cv2.putText(frame, f"pedestrian {d.confidence:.2f}", (d.x, max(0, d.y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2)
        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()
    print(f"Processed {frame_count} frames, {total_dets} pedestrian detections -> {args.output}")


if __name__ == "__main__":
    main()
