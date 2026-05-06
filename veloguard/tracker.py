"""
Multi-Object Tracking (MOT) with Kalman Filter.

Implements a production-grade tracker that:
- Assigns persistent IDs to detected objects across frames
- Uses Kalman filtering for state estimation and prediction
- Handles occlusions and missed detections gracefully
- Estimates object velocity for TTC calculations

Based on SORT (Simple Online Realtime Tracking) algorithm principles.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import deque

from .detector import Detection


@dataclass
class KalmanState:
    """
    Kalman filter state for 2D bounding box tracking.

    State vector: [cx, cy, area, aspect_ratio, vx, vy, va, var]
    - cx, cy: Bounding box center
    - area: Bounding box area
    - aspect_ratio: width / height
    - vx, vy: Velocity components
    - va: Area change rate
    - var: Aspect ratio change rate
    """
    # State transition matrix (constant velocity model)
    F: np.ndarray = field(default_factory=lambda: np.array([
        [1, 0, 0, 0, 1, 0, 0, 0],  # cx' = cx + vx
        [0, 1, 0, 0, 0, 1, 0, 0],  # cy' = cy + vy
        [0, 0, 1, 0, 0, 0, 1, 0],  # area' = area + va
        [0, 0, 0, 1, 0, 0, 0, 1],  # ar' = ar + var
        [0, 0, 0, 0, 1, 0, 0, 0],  # vx' = vx
        [0, 0, 0, 0, 0, 1, 0, 0],  # vy' = vy
        [0, 0, 0, 0, 0, 0, 1, 0],  # va' = va
        [0, 0, 0, 0, 0, 0, 0, 1],  # var' = var
    ], dtype=np.float32))

    # Observation matrix (we observe cx, cy, area, ar)
    H: np.ndarray = field(default_factory=lambda: np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0],
    ], dtype=np.float32))

    # Process noise covariance
    Q: np.ndarray = field(default_factory=lambda: np.eye(8, dtype=np.float32) * 0.01)

    # Measurement noise covariance
    R: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float32) * 1.0)

    # State estimate
    x: np.ndarray = field(default_factory=lambda: np.zeros(8, dtype=np.float32))

    # Error covariance
    P: np.ndarray = field(default_factory=lambda: np.eye(8, dtype=np.float32) * 100)


class KalmanBoxTracker:
    """
    Kalman filter tracker for a single bounding box.

    Tracks position, size, and velocity of one object.
    """

    _id_counter = 0

    def __init__(self, detection: Detection):
        """Initialize tracker with first detection."""
        KalmanBoxTracker._id_counter += 1
        self.track_id = KalmanBoxTracker._id_counter

        self.kf = KalmanState()
        self._init_state(detection)

        # Track metadata
        self.class_name = detection.class_name
        self.class_id = detection.class_id
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.hit_streak = 1

        # History for trajectory
        self.history: deque = deque(maxlen=30)
        self.history.append(self._get_position())

        # Store last detection confidence
        self.confidence = detection.confidence

    def _init_state(self, detection: Detection):
        """Initialize Kalman state from detection."""
        cx, cy = detection.bbox_center
        area = detection.bbox_width * detection.bbox_height
        ar = detection.bbox_width / max(detection.bbox_height, 1)

        self.kf.x = np.array([cx, cy, area, ar, 0, 0, 0, 0], dtype=np.float32)

        # Initialize covariance with high uncertainty for velocities
        self.kf.P = np.diag([10, 10, 100, 1, 1000, 1000, 1000, 1000]).astype(np.float32)

    def predict(self) -> np.ndarray:
        """
        Advance state prediction to next timestep.

        Returns:
            Predicted bounding box [x1, y1, x2, y2]
        """
        # Predict state
        self.kf.x = self.kf.F @ self.kf.x
        self.kf.P = self.kf.F @ self.kf.P @ self.kf.F.T + self.kf.Q

        self.age += 1
        self.time_since_update += 1

        return self._state_to_bbox()

    def update(self, detection: Detection):
        """
        Update state with new detection.

        Args:
            detection: Matched detection
        """
        # Measurement
        cx, cy = detection.bbox_center
        area = detection.bbox_width * detection.bbox_height
        ar = detection.bbox_width / max(detection.bbox_height, 1)
        z = np.array([cx, cy, area, ar], dtype=np.float32)

        # Kalman gain
        S = self.kf.H @ self.kf.P @ self.kf.H.T + self.kf.R
        K = self.kf.P @ self.kf.H.T @ np.linalg.inv(S)

        # Update state
        y = z - self.kf.H @ self.kf.x  # Innovation
        self.kf.x = self.kf.x + K @ y

        # Update covariance
        I = np.eye(8, dtype=np.float32)
        self.kf.P = (I - K @ self.kf.H) @ self.kf.P

        # Update metadata
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.confidence = detection.confidence
        self.class_name = detection.class_name

        # Store position in history
        self.history.append(self._get_position())

    def _state_to_bbox(self) -> np.ndarray:
        """Convert Kalman state to bounding box."""
        cx, cy, area, ar = self.kf.x[:4]

        # Prevent invalid values
        area = max(area, 1)
        ar = max(ar, 0.1)

        w = np.sqrt(area * ar)
        h = area / max(w, 1)

        return np.array([
            cx - w / 2,
            cy - h / 2,
            cx + w / 2,
            cy + h / 2
        ])

    def _get_position(self) -> Tuple[float, float]:
        """Get current center position."""
        return (float(self.kf.x[0]), float(self.kf.x[1]))

    def get_velocity(self) -> Tuple[float, float]:
        """Get estimated velocity in pixels/frame."""
        return (float(self.kf.x[4]), float(self.kf.x[5]))

    def get_velocity_magnitude(self) -> float:
        """Get velocity magnitude in pixels/frame."""
        vx, vy = self.get_velocity()
        return np.sqrt(vx**2 + vy**2)

    def get_trajectory(self) -> List[Tuple[float, float]]:
        """Get position history."""
        return list(self.history)

    def predict_future_position(self, frames_ahead: int = 10) -> Tuple[float, float]:
        """Predict position N frames into the future."""
        vx, vy = self.get_velocity()
        cx, cy = self._get_position()
        return (cx + vx * frames_ahead, cy + vy * frames_ahead)


@dataclass
class TrackedObject:
    """Tracked object with full state information."""
    track_id: int
    class_name: str
    class_id: int
    confidence: float
    bbox: Tuple[int, int, int, int]
    center: Tuple[float, float]
    velocity: Tuple[float, float]
    velocity_magnitude: float
    age: int
    hits: int
    trajectory: List[Tuple[float, float]]

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 3),
            "bbox": self.bbox,
            "center": (round(self.center[0], 1), round(self.center[1], 1)),
            "velocity_px": (round(self.velocity[0], 2), round(self.velocity[1], 2)),
            "velocity_magnitude": round(self.velocity_magnitude, 2),
            "age": self.age,
            "hits": self.hits,
        }


class MultiObjectTracker:
    """
    Multi-Object Tracker using Kalman filtering and Hungarian assignment.

    Features:
    - Persistent object IDs across frames
    - Kalman filter for smooth state estimation
    - Velocity estimation for each tracked object
    - Configurable association thresholds
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
    ):
        """
        Initialize tracker.

        Args:
            max_age: Max frames to keep track without detection
            min_hits: Min detections before track is confirmed
            iou_threshold: Min IoU for detection-track association
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold

        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0

    def reset(self):
        """Reset tracker state."""
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker._id_counter = 0

    def update(self, detections: List[Detection]) -> List[TrackedObject]:
        """
        Update tracker with new detections.

        Args:
            detections: List of detections for current frame

        Returns:
            List of currently tracked objects
        """
        self.frame_count += 1

        # Predict new locations for existing trackers
        predicted_boxes = []
        for tracker in self.trackers:
            bbox = tracker.predict()
            predicted_boxes.append(bbox)

        # Associate detections with trackers
        matched, unmatched_dets, unmatched_trks = self._associate(
            detections, predicted_boxes
        )

        # Update matched trackers
        for det_idx, trk_idx in matched:
            self.trackers[trk_idx].update(detections[det_idx])

        # Create new trackers for unmatched detections
        for det_idx in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(detections[det_idx]))

        # Remove dead trackers
        self.trackers = [
            t for t in self.trackers
            if t.time_since_update <= self.max_age
        ]

        # Return confirmed tracks
        return self._get_active_tracks()

    def _associate(
        self,
        detections: List[Detection],
        predicted_boxes: List[np.ndarray],
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Associate detections with existing trackers using IoU and Hungarian algorithm.
        """
        if not predicted_boxes or not detections:
            return [], list(range(len(detections))), list(range(len(predicted_boxes)))

        # Compute IoU matrix
        n_det = len(detections)
        n_trk = len(predicted_boxes)
        iou_matrix = np.zeros((n_det, n_trk), dtype=np.float32)

        for d, det in enumerate(detections):
            det_box = np.array(det.bbox)
            for t, trk_box in enumerate(predicted_boxes):
                iou_matrix[d, t] = self._iou(det_box, trk_box)

        # Hungarian assignment (minimize cost = maximize IoU)
        cost_matrix = 1 - iou_matrix
        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        # Filter by IoU threshold
        matched = []
        unmatched_dets = set(range(n_det))
        unmatched_trks = set(range(n_trk))

        for d, t in zip(row_indices, col_indices):
            if iou_matrix[d, t] >= self.iou_threshold:
                matched.append((d, t))
                unmatched_dets.discard(d)
                unmatched_trks.discard(t)

        return matched, list(unmatched_dets), list(unmatched_trks)

    def _iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """Compute IoU between two boxes [x1, y1, x2, y2]."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)

        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

        union = area1 + area2 - inter

        return inter / max(union, 1e-6)

    def _get_active_tracks(self) -> List[TrackedObject]:
        """Get list of confirmed active tracks."""
        active = []

        for tracker in self.trackers:
            # Only return confirmed tracks
            if tracker.hits >= self.min_hits and tracker.time_since_update == 0:
                bbox = tracker._state_to_bbox()

                active.append(TrackedObject(
                    track_id=tracker.track_id,
                    class_name=tracker.class_name,
                    class_id=tracker.class_id,
                    confidence=tracker.confidence,
                    bbox=tuple(map(int, bbox)),
                    center=tracker._get_position(),
                    velocity=tracker.get_velocity(),
                    velocity_magnitude=tracker.get_velocity_magnitude(),
                    age=tracker.age,
                    hits=tracker.hits,
                    trajectory=tracker.get_trajectory(),
                ))

        return active

    def get_all_tracks(self) -> List[TrackedObject]:
        """Get all tracks including unconfirmed."""
        tracks = []
        for tracker in self.trackers:
            bbox = tracker._state_to_bbox()
            tracks.append(TrackedObject(
                track_id=tracker.track_id,
                class_name=tracker.class_name,
                class_id=tracker.class_id,
                confidence=tracker.confidence,
                bbox=tuple(map(int, bbox)),
                center=tracker._get_position(),
                velocity=tracker.get_velocity(),
                velocity_magnitude=tracker.get_velocity_magnitude(),
                age=tracker.age,
                hits=tracker.hits,
                trajectory=tracker.get_trajectory(),
            ))
        return tracks
