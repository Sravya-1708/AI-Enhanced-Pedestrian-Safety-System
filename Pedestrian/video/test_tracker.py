"""Sanity test for CentroidTracker using scripted detection sequences
(no image data needed -- this validates the ID-assignment logic itself)."""

from centroid_tracker import CentroidTracker

tracker = CentroidTracker(max_disappeared=2, max_distance=50)

# Frame 1: two pedestrians appear
frame1 = [(100, 100, 40, 90), (300, 120, 40, 90)]
r1 = tracker.update(frame1)
print("Frame 1:", r1)
assert set(r1.keys()) == {0, 1}, "expected 2 new IDs"

# Frame 2: both move slightly -> same IDs should persist
frame2 = [(108, 102, 40, 90), (306, 118, 40, 90)]
r2 = tracker.update(frame2)
print("Frame 2:", r2)
assert set(r2.keys()) == {0, 1}, "IDs should persist across small motion"

# Frame 3: one pedestrian temporarily occluded (missing detection)
frame3 = [(315, 116, 40, 90)]
r3 = tracker.update(frame3)
print("Frame 3 (one missing):", r3)
assert 1 in r3, "ID 1 should still be tracked (within max_disappeared)"

# Frame 4: a new pedestrian enters far away -> should get a new ID
frame4 = [(320, 115, 40, 90), (500, 200, 40, 90)]
r4 = tracker.update(frame4)
print("Frame 4 (new pedestrian):", r4)
assert 2 in r4, "a new far-away detection should get a new ID"
assert len(r4) == 3 or len(r4) == 2  # ID 0 may have expired after 2 missed frames

print("\nAll tracker assertions passed.")
