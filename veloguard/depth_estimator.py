"""
Monocular Depth Estimation using Pinhole Camera Model.

Estimates object distance (Z-axis) from single camera images by comparing
detected bounding box dimensions to known real-world object sizes.

Mathematical Foundation:
------------------------
The pinhole camera model relates 3D world coordinates (X, Y, Z) to
2D image coordinates (u, v) via:

    u = fx * (X / Z) + cx
    v = fy * (Y / Z) + cy

Where:
    - fx, fy: Focal lengths in pixels
    - cx, cy: Principal point (image center)
    - Z: Depth (distance from camera)

Rearranging for depth estimation using known object width W_real:

    Z = fx * W_real / w_pixels

Or using height H_real:

    Z = fy * H_real / h_pixels

For robustness, we can combine both estimates with confidence weighting.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .config import CameraConfig, ObjectPriors, DEFAULT_SIMULATION_CONFIG
from .detector import Detection, DetectionResult


@dataclass
class DepthEstimate:
    """Depth estimation result for a single detection."""

    detection: Detection
    distance_m: float  # Estimated distance in meters
    distance_from_width: Optional[float]  # Z estimate using width
    distance_from_height: Optional[float]  # Z estimate using height
    confidence: float  # Estimation confidence [0-1]
    method: str  # 'width', 'height', 'combined', 'default'

    @property
    def distance_ft(self) -> float:
        """Distance in feet."""
        return self.distance_m * 3.28084

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "class_name": self.detection.class_name,
            "distance_m": round(self.distance_m, 2),
            "distance_ft": round(self.distance_ft, 2),
            "confidence": round(self.confidence, 3),
            "method": self.method,
            "bbox": self.detection.bbox,
        }


class PinholeDepthEstimator:
    """
    Monocular depth estimation using pinhole camera geometry.

    Uses known object dimensions (priors) and camera intrinsics to
    estimate distance from bounding box size in pixels.

    The estimation is most accurate when:
    - Object is facing the camera (minimal rotation)
    - Object is in center region of image (less lens distortion)
    - Known object class with accurate size priors
    """

    def __init__(
        self,
        camera_config: Optional[CameraConfig] = None,
        object_priors: Optional[ObjectPriors] = None,
        min_distance: float = 0.5,  # Minimum valid distance (m)
        max_distance: float = 200.0,  # Maximum valid distance (m)
        prefer_width: bool = True,  # Prefer width-based estimation
        combine_estimates: bool = True,  # Combine width/height estimates
    ):
        """
        Initialize the depth estimator.

        Args:
            camera_config: Camera intrinsic parameters
            object_priors: Known object dimensions
            min_distance: Minimum valid estimated distance (m)
            max_distance: Maximum valid estimated distance (m)
            prefer_width: Prefer width-based estimate when not combining
            combine_estimates: Use weighted combination of width/height
        """
        self.camera = camera_config or DEFAULT_SIMULATION_CONFIG
        self.priors = object_priors or ObjectPriors()
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.prefer_width = prefer_width
        self.combine_estimates = combine_estimates

        # Precomputed values for efficiency
        self._fx = self.camera.fx
        self._fy = self.camera.fy

    def estimate_distance(
        self,
        detection: Detection,
        override_width_m: Optional[float] = None,
        override_height_m: Optional[float] = None,
    ) -> DepthEstimate:
        """
        Estimate distance to a detected object.

        Uses the pinhole camera model:
            Z = f * W_real / w_pixels

        Args:
            detection: Detection with bounding box info
            override_width_m: Override known width in meters
            override_height_m: Override known height in meters

        Returns:
            DepthEstimate with distance and confidence
        """
        # Get known dimensions for this class
        dims = self.priors.get_dimensions(detection.class_name)

        if dims is not None:
            known_width_m, known_height_m = dims
        else:
            # Unknown class: use defaults
            known_width_m = 1.0
            known_height_m = 1.0

        # Apply overrides
        if override_width_m is not None:
            known_width_m = override_width_m
        if override_height_m is not None:
            known_height_m = override_height_m

        # Estimate distance from width
        z_width = None
        if detection.bbox_width > 0:
            z_width = self._estimate_z_from_width(known_width_m, detection.bbox_width)

        # Estimate distance from height
        z_height = None
        if detection.bbox_height > 0:
            z_height = self._estimate_z_from_height(known_height_m, detection.bbox_height)

        # Determine final estimate and method
        distance_m, method, confidence = self._combine_estimates(
            z_width, z_height, detection, dims is not None
        )

        # Clamp to valid range
        distance_m = np.clip(distance_m, self.min_distance, self.max_distance)

        return DepthEstimate(
            detection=detection,
            distance_m=distance_m,
            distance_from_width=z_width,
            distance_from_height=z_height,
            confidence=confidence,
            method=method,
        )

    def _estimate_z_from_width(self, width_m: float, width_px: int) -> float:
        """
        Estimate Z (depth) using width.

        Z = fx * W_real / w_pixels
        """
        return self._fx * width_m / width_px

    def _estimate_z_from_height(self, height_m: float, height_px: int) -> float:
        """
        Estimate Z (depth) using height.

        Z = fy * H_real / h_pixels
        """
        return self._fy * height_m / height_px

    def _combine_estimates(
        self,
        z_width: Optional[float],
        z_height: Optional[float],
        detection: Detection,
        has_prior: bool,
    ) -> Tuple[float, str, float]:
        """
        Combine width and height estimates with confidence weighting.

        Strategy:
        - If both available and combining enabled: weighted average
        - Otherwise: prefer width (more stable for vehicles)
        - Apply confidence based on:
            - Detection confidence
            - Whether class has known priors
            - Aspect ratio reasonableness
            - Image position (center is better)
        """
        base_confidence = detection.confidence

        # Known class bonus
        if has_prior:
            base_confidence *= 1.0
        else:
            base_confidence *= 0.5  # Unknown class penalty

        # Position confidence (center of image is better - less distortion)
        cx, cy = detection.bbox_center
        img_w = self.camera.image_width
        img_h = self.camera.image_height

        # Distance from center, normalized
        dist_from_center = np.sqrt(
            ((cx - img_w / 2) / (img_w / 2)) ** 2 + ((cy - img_h / 2) / (img_h / 2)) ** 2
        )
        position_factor = max(0.6, 1.0 - 0.3 * dist_from_center)
        base_confidence *= position_factor

        # Handle available estimates
        if z_width is not None and z_height is not None:
            if self.combine_estimates:
                # Weighted combination - width typically more reliable for vehicles
                w_weight = 0.7 if self.prefer_width else 0.5
                h_weight = 1.0 - w_weight
                distance_m = w_weight * z_width + h_weight * z_height
                method = "combined"

                # Check consistency between estimates
                ratio = z_width / z_height if z_height > 0 else 1.0
                consistency = 1.0 - min(abs(ratio - 1.0), 0.5)  # Penalize if very different
                base_confidence *= consistency
            else:
                distance_m = z_width if self.prefer_width else z_height
                method = "width" if self.prefer_width else "height"

        elif z_width is not None:
            distance_m = z_width
            method = "width"
            base_confidence *= 0.85  # Slight penalty for single measurement

        elif z_height is not None:
            distance_m = z_height
            method = "height"
            base_confidence *= 0.8  # Height-only less reliable

        else:
            # No valid measurements - use default estimate
            distance_m = 10.0  # Default fallback
            method = "default"
            base_confidence *= 0.1

        return distance_m, method, np.clip(base_confidence, 0.0, 1.0)

    def estimate_batch(self, detections: List[Detection]) -> List[DepthEstimate]:
        """Estimate distances for multiple detections."""
        return [self.estimate_distance(d) for d in detections]

    def process_detection_result(
        self, result: DetectionResult
    ) -> Tuple[DetectionResult, List[DepthEstimate]]:
        """
        Process a DetectionResult and add depth estimates.

        Args:
            result: DetectionResult from detector

        Returns:
            Tuple of (original result, list of depth estimates)
        """
        depth_estimates = self.estimate_batch(result.detections)
        return result, depth_estimates

    def compute_3d_position(
        self, detection: Detection, depth_estimate: DepthEstimate
    ) -> Tuple[float, float, float]:
        """
        Compute 3D world position (X, Y, Z) from detection and depth.

        Uses pinhole camera model inverse:
            X = (u - cx) * Z / fx
            Y = (v - cy) * Z / fy

        Returns:
            (X, Y, Z) in meters, camera-centric coordinates
            - X: Lateral position (right is positive)
            - Y: Vertical position (down is positive)
            - Z: Depth (forward is positive)
        """
        u, v = detection.bbox_center
        Z = depth_estimate.distance_m

        X = (u - self.camera.cx) * Z / self._fx
        Y = (v - self.camera.cy) * Z / self._fy

        return (X, Y, Z)

    def get_collision_risk(
        self,
        depth_estimates: List[DepthEstimate],
        danger_threshold_m: float = 5.0,
        warning_threshold_m: float = 15.0,
    ) -> dict:
        """
        Analyze collision risk based on depth estimates.

        Args:
            depth_estimates: List of depth estimates
            danger_threshold_m: Distance considered dangerous
            warning_threshold_m: Distance for warnings

        Returns:
            Risk assessment dictionary
        """
        if not depth_estimates:
            return {"risk_level": "none", "closest_object": None, "objects_in_danger": 0}

        # Sort by distance
        sorted_estimates = sorted(depth_estimates, key=lambda d: d.distance_m)
        closest = sorted_estimates[0]

        # Count objects in each zone
        in_danger = sum(1 for d in depth_estimates if d.distance_m < danger_threshold_m)
        in_warning = sum(
            1
            for d in depth_estimates
            if danger_threshold_m <= d.distance_m < warning_threshold_m
        )

        # Determine risk level
        if closest.distance_m < danger_threshold_m:
            risk_level = "danger"
        elif closest.distance_m < warning_threshold_m:
            risk_level = "warning"
        else:
            risk_level = "safe"

        return {
            "risk_level": risk_level,
            "closest_object": {
                "class": closest.detection.class_name,
                "distance_m": round(closest.distance_m, 2),
                "confidence": round(closest.confidence, 3),
            },
            "objects_in_danger": in_danger,
            "objects_in_warning": in_warning,
        }
