"""
tracker.py
Wraps Tryolabs' Norfair tracker (same library used in the original paper).
Maps raw detections -> persistent track IDs across frames.
"""

import numpy as np
from norfair import Detection, Tracker


def bbox_to_centroid(bbox):
    """Convert (x1,y1,x2,y2) -> np.array([cx, cy])"""
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=float)


def euclidean_distance(detection, tracked_object):
    return np.linalg.norm(detection.points - tracked_object.estimate)


class MaskTracker:
    def __init__(self, distance_threshold=80, hit_counter_max=15):
        """
        distance_threshold : max pixel distance to associate a detection with a track
        hit_counter_max    : frames a track is kept alive without a matching detection
        """
        self.tracker = Tracker(
            distance_function=euclidean_distance,
            distance_threshold=distance_threshold,
            hit_counter_max=hit_counter_max,
        )

    def update(self, detections: list):
        """
        detections : list of dicts from YOLODetector.detect()
        Returns    : list of norfair TrackedObject instances
        """
        norfair_dets = []
        for d in detections:
            centroid = bbox_to_centroid(d["bbox"])
            norfair_dets.append(
                Detection(
                    points=centroid,
                    scores=np.array([d["confidence"]]),
                    label=d["class_id"],
                    data=d,          # carry raw detection along
                )
            )

        return self.tracker.update(detections=norfair_dets)
