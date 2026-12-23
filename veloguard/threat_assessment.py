"""
Advanced Threat Assessment Module.

Implements comprehensive collision risk analysis:
- Time-to-Collision (TTC) calculation
- Trajectory prediction with uncertainty
- Multi-factor threat scoring
- Lane-aware risk assessment
- Collision cone analysis

Mathematical Foundation:
------------------------
TTC = Distance / Closing_Velocity

For monocular vision, we estimate closing velocity from:
1. Rate of change of bounding box size (inverse depth change)
2. Tracked object velocity in image space
3. Known object dimensions and camera intrinsics

Risk Score combines:
- TTC (exponential decay)
- Object class threat level
- Trajectory intersection probability
- Distance proximity
- Confidence weighting
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np
from collections import deque

from .tracker import TrackedObject
from .depth_estimator import DepthEstimate


class ThreatLevel(Enum):
    """Threat classification levels."""
    CRITICAL = 4  # Immediate collision risk
    HIGH = 3      # Dangerous, requires action
    MEDIUM = 2    # Monitor closely
    LOW = 1       # Present but not threatening
    NONE = 0      # No threat


@dataclass
class TTCEstimate:
    """Time-to-Collision estimate for a tracked object."""
    track_id: int
    ttc_seconds: float  # Time to collision (inf if diverging)
    closing_velocity_mps: float  # Closing speed in m/s
    is_approaching: bool  # True if object is getting closer
    confidence: float  # Estimate confidence [0-1]
    method: str  # Estimation method used


@dataclass
class ThreatAssessment:
    """Complete threat assessment for a tracked object."""
    track_id: int
    class_name: str
    threat_level: ThreatLevel
    risk_score: float  # 0-100 composite score
    ttc: TTCEstimate
    distance_m: float
    predicted_path: List[Tuple[float, float]]  # Future positions
    collision_probability: float  # 0-1 probability
    recommended_action: str

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "threat_level": self.threat_level.name,
            "risk_score": round(self.risk_score, 1),
            "ttc_seconds": round(self.ttc.ttc_seconds, 2) if self.ttc.ttc_seconds < 999 else "inf",
            "closing_velocity_mps": round(self.ttc.closing_velocity_mps, 2),
            "distance_m": round(self.distance_m, 2),
            "collision_probability": round(self.collision_probability, 3),
            "recommended_action": self.recommended_action,
        }


class DepthHistory:
    """Tracks depth estimates over time for TTC calculation."""

    def __init__(self, max_history: int = 30):
        self.history: Dict[int, deque] = {}  # track_id -> deque of (timestamp, depth)
        self.max_history = max_history
        self._frame_count = 0

    def update(self, track_id: int, depth_m: float):
        """Add depth measurement for track."""
        self._frame_count += 1

        if track_id not in self.history:
            self.history[track_id] = deque(maxlen=self.max_history)

        self.history[track_id].append((self._frame_count, depth_m))

    def get_depth_velocity(self, track_id: int, fps: float = 30.0) -> Optional[float]:
        """
        Compute depth change rate (closing velocity) in m/s.

        Positive = approaching, Negative = receding
        """
        if track_id not in self.history:
            return None

        hist = self.history[track_id]
        if len(hist) < 3:  # Need at least 3 points for robust estimate
            return None

        # Use linear regression for robust velocity estimation
        frames = np.array([h[0] for h in hist])
        depths = np.array([h[1] for h in hist])

        # Normalize frames
        frames = frames - frames[0]

        # Linear fit: depth = slope * frame + intercept
        # slope is depth change per frame
        if len(frames) > 1:
            coeffs = np.polyfit(frames, depths, 1)
            depth_per_frame = coeffs[0]

            # Convert to m/s (negative because decreasing depth = approaching)
            depth_velocity_mps = -depth_per_frame * fps

            return depth_velocity_mps

        return None

    def cleanup(self, active_track_ids: List[int]):
        """Remove history for dead tracks."""
        dead_ids = set(self.history.keys()) - set(active_track_ids)
        for track_id in dead_ids:
            del self.history[track_id]


class ThreatAssessor:
    """
    Advanced threat assessment engine.

    Analyzes tracked objects to determine collision risk using:
    - Time-to-Collision (TTC) analysis
    - Multi-factor risk scoring
    - Trajectory prediction
    - Class-based threat weighting
    """

    # Class-based threat weights (higher = more dangerous)
    CLASS_THREAT_WEIGHTS: Dict[str, float] = {
        "person": 1.0,      # Highest priority - pedestrians
        "bicycle": 0.9,     # Vulnerable road users
        "motorcycle": 0.85,
        "car": 0.7,
        "truck": 0.75,      # Large vehicles
        "bus": 0.75,
        "dog": 0.6,
        "cat": 0.4,
        "traffic light": 0.1,
        "stop sign": 0.1,
    }

    # TTC thresholds (seconds)
    TTC_CRITICAL = 1.5
    TTC_HIGH = 3.0
    TTC_MEDIUM = 5.0
    TTC_LOW = 10.0

    # Distance thresholds (meters)
    DIST_CRITICAL = 3.0
    DIST_HIGH = 8.0
    DIST_MEDIUM = 15.0
    DIST_LOW = 30.0

    def __init__(
        self,
        fps: float = 30.0,
        ego_lane_width: float = 3.5,  # meters
        prediction_horizon: int = 30,  # frames
        ttc_thresholds: Optional[Dict[str, float]] = None,
        dist_thresholds: Optional[Dict[str, float]] = None,
    ):
        """
        Initialize threat assessor.

        Args:
            fps: Camera frame rate
            ego_lane_width: Assumed ego vehicle lane width
            prediction_horizon: Frames to predict ahead
            ttc_thresholds: Override TTC bands, keys: critical/high/medium/low
            dist_thresholds: Override distance bands, keys: critical/high/medium/low
        """
        self.fps = fps
        self.ego_lane_width = ego_lane_width
        self.prediction_horizon = prediction_horizon

        # Instance-level thresholds shadow the class defaults, so callers can
        # tune the bands from config.yaml without touching the class.
        ttc = ttc_thresholds or {}
        self.TTC_CRITICAL = ttc.get("critical", self.TTC_CRITICAL)
        self.TTC_HIGH = ttc.get("high", self.TTC_HIGH)
        self.TTC_MEDIUM = ttc.get("medium", self.TTC_MEDIUM)
        self.TTC_LOW = ttc.get("low", self.TTC_LOW)

        dist = dist_thresholds or {}
        self.DIST_CRITICAL = dist.get("critical", self.DIST_CRITICAL)
        self.DIST_HIGH = dist.get("high", self.DIST_HIGH)
        self.DIST_MEDIUM = dist.get("medium", self.DIST_MEDIUM)
        self.DIST_LOW = dist.get("low", self.DIST_LOW)

        self.depth_history = DepthHistory()

    def assess(
        self,
        tracked_objects: List[TrackedObject],
        depth_estimates: Dict[int, DepthEstimate],  # track_id -> depth
        image_width: int,
        camera_fx: float,
    ) -> List[ThreatAssessment]:
        """
        Perform comprehensive threat assessment.

        Args:
            tracked_objects: List of tracked objects
            depth_estimates: Depth estimates keyed by track_id
            image_width: Image width in pixels
            camera_fx: Camera focal length in pixels

        Returns:
            List of threat assessments, sorted by risk
        """
        assessments = []

        # Update depth history
        for track in tracked_objects:
            if track.track_id in depth_estimates:
                self.depth_history.update(
                    track.track_id,
                    depth_estimates[track.track_id].distance_m
                )

        # Cleanup dead tracks
        active_ids = [t.track_id for t in tracked_objects]
        self.depth_history.cleanup(active_ids)

        # Assess each tracked object
        for track in tracked_objects:
            if track.track_id not in depth_estimates:
                continue

            depth = depth_estimates[track.track_id]

            # Compute TTC
            ttc = self._compute_ttc(track, depth)

            # Predict trajectory
            predicted_path = self._predict_trajectory(track, depth, camera_fx)

            # Compute collision probability
            collision_prob = self._compute_collision_probability(
                track, depth, predicted_path, image_width
            )

            # Compute composite risk score
            risk_score = self._compute_risk_score(
                track, depth, ttc, collision_prob
            )

            # Determine threat level
            threat_level = self._classify_threat(risk_score, ttc, depth.distance_m)

            # Recommend action
            action = self._recommend_action(threat_level, track, ttc)

            assessments.append(ThreatAssessment(
                track_id=track.track_id,
                class_name=track.class_name,
                threat_level=threat_level,
                risk_score=risk_score,
                ttc=ttc,
                distance_m=depth.distance_m,
                predicted_path=predicted_path,
                collision_probability=collision_prob,
                recommended_action=action,
            ))

        # Sort by risk (highest first)
        assessments.sort(key=lambda a: a.risk_score, reverse=True)

        return assessments

    def _compute_ttc(
        self,
        track: TrackedObject,
        depth: DepthEstimate,
    ) -> TTCEstimate:
        """
        Compute Time-to-Collision.

        Uses depth change rate from historical measurements.
        """
        closing_velocity = self.depth_history.get_depth_velocity(
            track.track_id, self.fps
        )

        if closing_velocity is None or closing_velocity <= 0.01:
            # No valid velocity or object is receding
            return TTCEstimate(
                track_id=track.track_id,
                ttc_seconds=float('inf'),
                closing_velocity_mps=closing_velocity or 0.0,
                is_approaching=False,
                confidence=0.3 if closing_velocity is None else 0.7,
                method="depth_rate" if closing_velocity else "insufficient_data",
            )

        # TTC = Distance / Closing Velocity
        ttc_seconds = depth.distance_m / closing_velocity

        # Clamp to reasonable range
        ttc_seconds = min(ttc_seconds, 999.0)

        # Confidence based on depth estimate and history length
        hist_len = len(self.depth_history.history.get(track.track_id, []))
        confidence = min(0.5 + (hist_len / 30) * 0.5, 1.0) * depth.confidence

        return TTCEstimate(
            track_id=track.track_id,
            ttc_seconds=ttc_seconds,
            closing_velocity_mps=closing_velocity,
            is_approaching=True,
            confidence=confidence,
            method="depth_rate",
        )

    def _predict_trajectory(
        self,
        track: TrackedObject,
        depth: DepthEstimate,
        camera_fx: float,
    ) -> List[Tuple[float, float]]:
        """
        Predict future trajectory in image coordinates.

        Uses constant velocity model with simple linear extrapolation.
        Returns list of (x, y) positions for future frames.
        """
        trajectory = []
        vx, vy = track.velocity
        cx, cy = track.center

        for i in range(1, self.prediction_horizon + 1):
            future_x = cx + vx * i
            future_y = cy + vy * i
            trajectory.append((future_x, future_y))

        return trajectory

    def _compute_collision_probability(
        self,
        track: TrackedObject,
        depth: DepthEstimate,
        predicted_path: List[Tuple[float, float]],
        image_width: int,
    ) -> float:
        """
        Estimate probability of collision.

        Based on:
        - Predicted trajectory intersection with ego path
        - TTC
        - Lateral position uncertainty
        """
        # Ego vehicle assumed at image center
        ego_center_x = image_width / 2

        # Current lateral offset from center (normalized)
        current_offset = abs(track.center[0] - ego_center_x) / (image_width / 2)

        # Check if trajectory crosses center
        crosses_center = False
        for px, py in predicted_path:
            if abs(px - ego_center_x) < image_width * 0.15:  # Within 15% of center
                crosses_center = True
                break

        # Base probability from lateral position
        lateral_prob = max(0, 1 - current_offset * 1.5)

        # TTC factor
        closing_vel = self.depth_history.get_depth_velocity(track.track_id, self.fps)
        if closing_vel and closing_vel > 0:
            ttc = depth.distance_m / closing_vel
            ttc_factor = np.exp(-ttc / 5.0)  # Exponential decay
        else:
            ttc_factor = 0.1

        # Distance factor
        dist_factor = np.exp(-depth.distance_m / 20.0)

        # Combine factors
        base_prob = (lateral_prob * 0.4 + ttc_factor * 0.4 + dist_factor * 0.2)

        # Boost if trajectory crosses center
        if crosses_center:
            base_prob = min(base_prob * 1.5, 1.0)

        return np.clip(base_prob, 0, 1)

    def _compute_risk_score(
        self,
        track: TrackedObject,
        depth: DepthEstimate,
        ttc: TTCEstimate,
        collision_prob: float,
    ) -> float:
        """
        Compute composite risk score (0-100).

        Combines multiple risk factors with weighted scoring.
        """
        # TTC component (0-40 points)
        if ttc.ttc_seconds < self.TTC_CRITICAL:
            ttc_score = 40
        elif ttc.ttc_seconds < self.TTC_HIGH:
            ttc_score = 30 + 10 * (1 - (ttc.ttc_seconds - self.TTC_CRITICAL) /
                                   (self.TTC_HIGH - self.TTC_CRITICAL))
        elif ttc.ttc_seconds < self.TTC_MEDIUM:
            ttc_score = 15 + 15 * (1 - (ttc.ttc_seconds - self.TTC_HIGH) /
                                    (self.TTC_MEDIUM - self.TTC_HIGH))
        elif ttc.ttc_seconds < self.TTC_LOW:
            ttc_score = 5 + 10 * (1 - (ttc.ttc_seconds - self.TTC_MEDIUM) /
                                  (self.TTC_LOW - self.TTC_MEDIUM))
        else:
            ttc_score = 5 * max(0, 1 - ttc.ttc_seconds / 30)

        # Distance component (0-30 points)
        if depth.distance_m < self.DIST_CRITICAL:
            dist_score = 30
        elif depth.distance_m < self.DIST_HIGH:
            dist_score = 20 + 10 * (1 - (depth.distance_m - self.DIST_CRITICAL) /
                                    (self.DIST_HIGH - self.DIST_CRITICAL))
        elif depth.distance_m < self.DIST_MEDIUM:
            dist_score = 10 + 10 * (1 - (depth.distance_m - self.DIST_HIGH) /
                                     (self.DIST_MEDIUM - self.DIST_HIGH))
        else:
            dist_score = 10 * max(0, 1 - depth.distance_m / self.DIST_LOW)

        # Class threat weight (0-15 points)
        class_weight = self.CLASS_THREAT_WEIGHTS.get(track.class_name.lower(), 0.5)
        class_score = class_weight * 15

        # Collision probability (0-15 points)
        prob_score = collision_prob * 15

        # Combine scores
        total = ttc_score + dist_score + class_score + prob_score

        # Apply confidence scaling
        confidence_factor = (track.confidence + depth.confidence + ttc.confidence) / 3
        total *= (0.5 + 0.5 * confidence_factor)

        return np.clip(total, 0, 100)

    def _classify_threat(
        self,
        risk_score: float,
        ttc: TTCEstimate,
        distance_m: float,
    ) -> ThreatLevel:
        """Classify threat level from risk factors."""
        # Immediate danger conditions
        if risk_score >= 80 or (ttc.is_approaching and ttc.ttc_seconds < self.TTC_CRITICAL):
            return ThreatLevel.CRITICAL

        if risk_score >= 60 or (ttc.is_approaching and ttc.ttc_seconds < self.TTC_HIGH):
            return ThreatLevel.HIGH

        if risk_score >= 40 or distance_m < self.DIST_HIGH:
            return ThreatLevel.MEDIUM

        if risk_score >= 20:
            return ThreatLevel.LOW

        return ThreatLevel.NONE

    def _recommend_action(
        self,
        threat_level: ThreatLevel,
        track: TrackedObject,
        ttc: TTCEstimate,
    ) -> str:
        """Generate recommended action based on threat assessment."""
        if threat_level == ThreatLevel.CRITICAL:
            if track.class_name in ["person", "bicycle", "motorcycle"]:
                return "EMERGENCY_BRAKE - Vulnerable road user"
            return "EMERGENCY_BRAKE - Imminent collision"

        if threat_level == ThreatLevel.HIGH:
            if ttc.is_approaching:
                return "BRAKE - Reduce speed immediately"
            return "MONITOR - High proximity alert"

        if threat_level == ThreatLevel.MEDIUM:
            return "CAUTION - Maintain awareness"

        if threat_level == ThreatLevel.LOW:
            return "OBSERVE - Track object"

        return "CLEAR - No action needed"

    def get_highest_threat(
        self,
        assessments: List[ThreatAssessment],
    ) -> Optional[ThreatAssessment]:
        """Get the highest threat object."""
        if not assessments:
            return None
        return max(assessments, key=lambda a: a.risk_score)

    def get_scene_summary(
        self,
        assessments: List[ThreatAssessment],
    ) -> dict:
        """Generate scene-level threat summary."""
        if not assessments:
            return {
                "scene_threat_level": "CLEAR",
                "total_objects": 0,
                "critical_count": 0,
                "high_count": 0,
                "nearest_object": None,
                "fastest_approaching": None,
            }

        threat_counts = {level: 0 for level in ThreatLevel}
        for a in assessments:
            threat_counts[a.threat_level] += 1

        # Find nearest and fastest approaching
        nearest = min(assessments, key=lambda a: a.distance_m)
        approaching = [a for a in assessments if a.ttc.is_approaching]
        fastest = min(approaching, key=lambda a: a.ttc.ttc_seconds) if approaching else None

        # Determine scene threat level
        if threat_counts[ThreatLevel.CRITICAL] > 0:
            scene_level = "CRITICAL"
        elif threat_counts[ThreatLevel.HIGH] > 0:
            scene_level = "HIGH"
        elif threat_counts[ThreatLevel.MEDIUM] > 0:
            scene_level = "MEDIUM"
        elif threat_counts[ThreatLevel.LOW] > 0:
            scene_level = "LOW"
        else:
            scene_level = "CLEAR"

        return {
            "scene_threat_level": scene_level,
            "total_objects": len(assessments),
            "critical_count": threat_counts[ThreatLevel.CRITICAL],
            "high_count": threat_counts[ThreatLevel.HIGH],
            "medium_count": threat_counts[ThreatLevel.MEDIUM],
            "nearest_object": {
                "class": nearest.class_name,
                "distance_m": round(nearest.distance_m, 2),
                "track_id": nearest.track_id,
            },
            "fastest_approaching": {
                "class": fastest.class_name,
                "ttc_seconds": round(fastest.ttc.ttc_seconds, 2),
                "track_id": fastest.track_id,
            } if fastest else None,
        }
