"""
Live pedestrian detection viewer.
------------------------------------
Plays your video in a window with detection boxes and tracking IDs drawn on
top IN REAL TIME. Nothing is saved to disk -- this is for watching the
system work, not producing a deliverable file.

Uses the exact same detector backends and tracker as video_pipeline.py, so
results are identical -- this just shows them live instead of writing them.

Controls while running:
    q or ESC   -> quit
    space      -> pause / resume

Usage:
    python live_pipeline.py --input ..\\gettyimages-117468495-640_adpp.mp4
    python live_pipeline.py --input 0                    # webcam
    python live_pipeline.py --input myvideo.mp4 --backend yolo --model yolov8n.pt
"""

import argparse
import time

import cv2

from centroid_tracker import CentroidTracker
from video_pipeline import build_backend, color_for_id, filter_by_roi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Video file path, or '0' for webcam")
    parser.add_argument("--backend", choices=["hog", "yolo"], default="hog")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO weights (yolo backend only)")
    parser.add_argument("--scale", type=float, default=1.0, help="Resize factor for display (e.g. 0.75 to shrink)")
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
    frame_delay = max(1, int(1000 / fps_in))  # ms between frames for real-time playback

    tracker = CentroidTracker(max_disappeared=15, max_distance=90)
    window_name = f"Pedestrian Detection - Live ({detector.name})  [q=quit, space=pause]"

    paused = False
    frame_idx = 0

    print("Starting live view... press 'q' or ESC in the window to quit, space to pause.")

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("End of video (or webcam disconnected).")
                break

            if args.scale != 1.0:
                frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale)

            t0 = time.time()
            detections = detector.detect(frame)
            detections = filter_by_roi(detections, frame.shape[1], args.exclude_right_frac, args.exclude_left_frac)
            infer_ms = (time.time() - t0) * 1000

            tracked = tracker.update(detections)

            for object_id, (x, y, bw, bh) in tracked.items():
                color = color_for_id(object_id)
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
                cv2.putText(frame, f"ID {object_id}", (x, max(0, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            cv2.putText(frame, f"frame {frame_idx} | {len(detections)} det | {infer_ms:.0f} ms/frame",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            cv2.imshow(window_name, frame)
            frame_idx += 1

        key = cv2.waitKey(frame_delay if not paused else 30) & 0xFF
        if key == ord("q") or key == 27:  # q or ESC
            break
        elif key == ord(" "):
            paused = not paused
            print("Paused" if paused else "Resumed")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Stopped after {frame_idx} frames.")


if __name__ == "__main__":
    main()
