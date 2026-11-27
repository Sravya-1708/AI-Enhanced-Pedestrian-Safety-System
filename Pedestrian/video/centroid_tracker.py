"""
Lightweight centroid tracker.

Works with ANY detector (HOG or YOLO) since it only needs bounding boxes in
per-frame. Assigns a persistent ID to each detected pedestrian by matching
centroids to the nearest existing track, and drops tracks that vanish for
more than `max_disappeared` frames (handles brief occlusion/misses).

This is intentionally simple (no Kalman filter / re-ID) so it's easy to
follow and swap out for DeepSORT/ByteTrack later if you need robustness in
crowded scenes -- see the note at the bottom of this file.
"""

from collections import OrderedDict
import numpy as np


class CentroidTracker:
    def __init__(self, max_disappeared: int = 15, max_distance: float = 80.0):
        self.next_id = 0
        self.objects = OrderedDict()       # id -> centroid (x, y)
        self.bboxes = OrderedDict()        # id -> (x, y, w, h)
        self.disappeared = OrderedDict()   # id -> frames since last seen
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def _register(self, centroid, bbox):
        self.objects[self.next_id] = centroid
        self.bboxes[self.next_id] = bbox
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def _deregister(self, object_id):
        del self.objects[object_id]
        del self.bboxes[object_id]
        del self.disappeared[object_id]

    def update(self, detections):
        """detections: list of (x, y, w, h). Returns dict {id: (x, y, w, h)}."""
        if len(detections) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self._deregister(object_id)
            return dict(self.bboxes)

        input_centroids = np.array([(x + w / 2, y + h / 2) for (x, y, w, h) in detections])

        if len(self.objects) == 0:
            for i, bbox in enumerate(detections):
                self._register(input_centroids[i], bbox)
        else:
            object_ids = list(self.objects.keys())
            object_centroids = np.array(list(self.objects.values()))

            D = np.linalg.norm(object_centroids[:, None] - input_centroids[None, :], axis=2)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()
            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > self.max_distance:
                    continue
                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.bboxes[object_id] = detections[col]
                self.disappeared[object_id] = 0
                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(D.shape[0])) - used_rows
            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self._deregister(object_id)

            unused_cols = set(range(D.shape[1])) - used_cols
            for col in unused_cols:
                self._register(input_centroids[col], detections[col])

        return dict(self.bboxes)


# Upgrade note: for dense crowds where pedestrians cross paths, replace this
# with DeepSORT or ByteTrack (both pip-installable), which add appearance
# embeddings / motion prediction on top of this same "match by nearest box"
# idea and handle ID-switching far better.
