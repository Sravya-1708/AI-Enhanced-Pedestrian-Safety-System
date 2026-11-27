"""
Video pedestrian detection + tracking pipeline.
--------------------------------------------------
Reads a video file (or webcam), runs a pedestrian detector on every frame,
tracks pedestrians across frames with persistent IDs, overlays boxes/IDs/FPS,
and writes an annotated output video.

Backends:
    --backend hog    Offline OpenCV HOG+SVM detector. No internet needed.
                      Works right now in any environment (this is the default).
    --backend yolo    YOLOv8 via `ultralytics`. Higher accuracy, real-time on
                      GPU. Requires: pip install ultralytics
                      (downloads model weights on first run -> needs internet).

Usage:
    # offline, works immediately
    python video_pipeline.py --input street.mp4 --output annotated.mp4 --backend hog

    # once you have internet + ultralytics installed
    python video_pipeline.py --input street.mp4 --output annotated.mp4 --backend yolo --model yolov8n.pt

    # webcam
    python video_pipeline.py --input 0 --output live_annotated.mp4 --backend yolo
"""

import argparse
import time

import cv2
import numpy as np

from centroid_tracker import CentroidTracker


def filter_pedestrian_shape(boxes, min_aspect=1.3, max_aspect=4.5, min_height=50, max_height=500):
    """Drops boxes that aren't proportioned like a standing person.
    A real pedestrian box is noticeably taller than wide; tree/foliage
    false positives from HOG are often closer to square or oddly tall/thin."""
    kept = []
    for (x, y, w, h) in boxes:
        if w <= 0:
            continue
        aspect = h / w
        if min_aspect <= aspect <= max_aspect and min_height <= h <= max_height:
            kept.append((x, y, w, h))
    return kept


def filter_by_roi(boxes, frame_width, exclude_right_frac=None, exclude_left_frac=None):
    """Drops boxes whose center falls in an excluded horizontal band.
    Useful for a FIXED/static camera shot where a specific false-positive
    trigger (a lamppost, a sign, a patterned wall section) sits in the same
    screen location every frame -- e.g. --exclude-right-frac 0.85 ignores
    the rightmost 15% of the frame. Only sensible for static shots; don't
    use this on a moving/panning camera."""
    if exclude_right_frac is None and exclude_left_frac is None:
        return boxes
    kept = []
    for (x, y, w, h) in boxes:
        cx = x + w / 2
        if exclude_right_frac is not None and cx > frame_width * exclude_right_frac:
            continue
        if exclude_left_frac is not None and cx < frame_width * exclude_left_frac:
            continue
        kept.append((x, y, w, h))
    return kept


class HOGBackend:
    """Offline baseline -- no internet, no extra install.

    HOG+SVM is a 2005-era detector and is prone to two failure modes:
    (1) false positives on background clutter (foliage, poles) that vaguely
    resembles a person-shaped gradient pattern, and (2) collapsing multiple
    nearby pedestrians into a single box, because OpenCV's built-in
    `groupThreshold` grouping merges overlapping detection windows too
    aggressively when people stand or walk close together.

    Fix for (1): raise `hit_threshold` and filter by body-like aspect ratio
    (see filter_pedestrian_shape). Fix for (2): disable OpenCV's internal
    grouping (groupThreshold=0) and replace it with IoU-based NMS, which
    only merges boxes that substantially overlap (i.e. duplicate detections
    of the SAME person), leaving separate nearby people as separate boxes.
    """
    name = "HOG+SVM"

    def __init__(self, hit_threshold: float = 0.3, nms_iou: float = 0.35):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.hit_threshold = hit_threshold
        self.nms_iou = nms_iou

    def detect(self, frame):
        rects, weights = self.hog.detectMultiScale(
            frame, winStride=(8, 8), padding=(8, 8), scale=1.05,
            hitThreshold=self.hit_threshold, groupThreshold=0,
        )
        if len(rects) == 0:
            return []

        boxes_xywh = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in rects]
        scores = [float(w) for w in weights]

        idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores, score_threshold=self.hit_threshold, nms_threshold=self.nms_iou)
        if len(idxs) == 0:
            return []
        kept = [boxes_xywh[i] for i in np.array(idxs).flatten()]
        return filter_pedestrian_shape(kept)


class YOLOBackend:
    """Higher-accuracy backend. Requires `pip install ultralytics` and
    internet access on first run to fetch pretrained weights."""
    name = "YOLOv8"
    PERSON_CLASS_ID = 0  # COCO class 0 = person

    def __init__(self, model_name: str = "yolov8n.pt", conf_threshold: float = 0.4):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError(
                "YOLO backend requires `pip install ultralytics` "
                "(needs internet the first time, to download weights)."
            ) from e
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold

    def detect(self, frame):
        results = self.model(frame, verbose=False)[0]
        boxes = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id != self.PERSON_CLASS_ID or conf < self.conf_threshold:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes.append((int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
        return boxes


def build_backend(name: str, model: str, hit_threshold: float = 0.5):
    if name == "hog":
        return HOGBackend(hit_threshold=hit_threshold)
    if name == "yolo":
        return YOLOBackend(model_name=model)
    raise ValueError(f"Unknown backend: {name}")


def color_for_id(object_id: int):
    # deterministic distinct-ish color per track ID
    rng_seed = (object_id * 37) % 255
    return (int((rng_seed * 3) % 255), int((rng_seed * 7) % 255), int((rng_seed * 11) % 255))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Video file path, or '0' for webcam")
    parser.add_argument("--output", default="annotated_output.mp4")
    parser.add_argument("--backend", choices=["hog", "yolo"], default="hog")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO weights (yolo backend only)")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit frames processed (for quick tests)")
    parser.add_argument("--hit-threshold", type=float, default=0.3,
                         help="HOG backend only: raise to reduce false positives (try 0.3-0.6)")
    parser.add_argument("--exclude-right-frac", type=float, default=None,
                         help="Static camera only: ignore detections in the rightmost fraction of frame, e.g. 0.85")
    parser.add_argument("--exclude-left-frac", type=float, default=None,
                         help="Static camera only: ignore detections in the leftmost fraction of frame, e.g. 0.05")
    args = parser.parse_args()

    detector = build_backend(args.backend, args.model, hit_threshold=args.hit_threshold)

    source = 0 if args.input == "0" else args.input
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.input}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.output, fourcc, fps_in, (w, h))

    tracker = CentroidTracker(max_disappeared=15, max_distance=90)

    frame_idx = 0
    total_detections = 0
    unique_ids_seen = set()
    t_start = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_frames and frame_idx >= args.max_frames:
            break

        t0 = time.time()
        detections = detector.detect(frame)
        detections = filter_by_roi(detections, w, args.exclude_right_frac, args.exclude_left_frac)
        infer_ms = (time.time() - t0) * 1000
        total_detections += len(detections)

        tracked = tracker.update(detections)
        unique_ids_seen.update(tracked.keys())

        for object_id, (x, y, bw, bh) in tracked.items():
            color = color_for_id(object_id)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
            cv2.putText(frame, f"ID {object_id}", (x, max(0, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        cv2.putText(frame, f"{detector.name} | frame {frame_idx} | "
                            f"{len(detections)} det | {infer_ms:.0f} ms/frame",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()

    elapsed = time.time() - t_start
    print(f"Backend: {detector.name}")
    print(f"Frames processed: {frame_idx}")
    print(f"Total detections across all frames: {total_detections}")
    print(f"Unique tracked pedestrian IDs: {len(unique_ids_seen)}")
    print(f"Elapsed: {elapsed:.2f}s ({frame_idx / elapsed:.1f} FPS avg)" if elapsed > 0 else "")
    print(f"Saved annotated video to: {args.output}")


if __name__ == "__main__":
    main()
