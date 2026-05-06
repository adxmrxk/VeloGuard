"""
Bird's Eye View (BEV) Projection Module.

Transforms detected objects from camera perspective to top-down view
for intuitive spatial understanding and planning.

Mathematical Foundation:
------------------------
Given camera intrinsics and depth estimates, project image points
to world coordinates, then transform to BEV plane.

World coordinates (camera-centric):
    X = (u - cx) * Z / fx  (lateral)
    Y = (v - cy) * Z / fy  (vertical, unused for BEV)
    Z = depth              (forward)

BEV coordinates:
    BEV_x = X (lateral position, scaled)
    BEV_y = Z (forward distance, scaled)
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
import numpy as np
import cv2

from .config import CameraConfig
from .tracker import TrackedObject
from .depth_estimator import DepthEstimate
from .threat_assessment import ThreatAssessment, ThreatLevel


@dataclass
class BEVConfig:
    """Configuration for BEV rendering."""
    # BEV image dimensions
    width: int = 400
    height: int = 600

    # World space coverage (meters)
    x_range: Tuple[float, float] = (-20.0, 20.0)  # Lateral: left/right
    z_range: Tuple[float, float] = (0.0, 60.0)    # Forward distance

    # Ego vehicle representation
    ego_width_m: float = 1.8
    ego_length_m: float = 4.5

    # Visual settings
    grid_spacing_m: float = 10.0
    show_grid: bool = True
    show_ego: bool = True
    show_trajectories: bool = True
    show_danger_zones: bool = True

    # Colors (BGR)
    background_color: Tuple[int, int, int] = (40, 40, 40)
    grid_color: Tuple[int, int, int] = (80, 80, 80)
    ego_color: Tuple[int, int, int] = (0, 200, 0)
    trajectory_color: Tuple[int, int, int] = (255, 200, 100)


@dataclass
class BEVObject:
    """Object representation in BEV space."""
    track_id: int
    class_name: str
    world_x: float  # Lateral position (meters, right is positive)
    world_z: float  # Forward distance (meters)
    width_m: float
    length_m: float
    heading: float  # Radians, 0 = forward
    velocity_x: float  # m/s lateral
    velocity_z: float  # m/s forward
    threat_level: Optional[ThreatLevel] = None

    def to_bev_coords(self, config: BEVConfig) -> Tuple[int, int]:
        """Convert world position to BEV image coordinates."""
        # Scale factors
        x_scale = config.width / (config.x_range[1] - config.x_range[0])
        z_scale = config.height / (config.z_range[1] - config.z_range[0])

        # Transform: world -> BEV pixel
        # X: center of BEV + lateral offset
        bev_x = int(config.width / 2 + self.world_x * x_scale)

        # Z: bottom of BEV - forward offset (flip so forward is up)
        bev_y = int(config.height - (self.world_z - config.z_range[0]) * z_scale)

        return (bev_x, bev_y)


class BEVProjector:
    """
    Projects camera detections to Bird's Eye View.

    Creates intuitive top-down visualization of the scene
    with ego vehicle at bottom center.
    """

    # Object dimensions (width, length) in meters
    OBJECT_DIMENSIONS: Dict[str, Tuple[float, float]] = {
        "car": (1.8, 4.5),
        "truck": (2.5, 8.0),
        "bus": (2.55, 12.0),
        "motorcycle": (0.8, 2.2),
        "bicycle": (0.6, 1.8),
        "person": (0.5, 0.5),
        "dog": (0.4, 0.6),
        "default": (1.5, 3.0),
    }

    # Threat level colors (BGR)
    THREAT_COLORS: Dict[ThreatLevel, Tuple[int, int, int]] = {
        ThreatLevel.CRITICAL: (0, 0, 255),    # Red
        ThreatLevel.HIGH: (0, 100, 255),      # Orange
        ThreatLevel.MEDIUM: (0, 200, 255),    # Yellow
        ThreatLevel.LOW: (0, 255, 100),       # Light green
        ThreatLevel.NONE: (0, 255, 0),        # Green
    }

    def __init__(
        self,
        camera_config: CameraConfig,
        bev_config: Optional[BEVConfig] = None,
    ):
        """
        Initialize BEV projector.

        Args:
            camera_config: Camera intrinsic parameters
            bev_config: BEV rendering configuration
        """
        self.camera = camera_config
        self.config = bev_config or BEVConfig()

        # Precompute scale factors
        self._x_scale = self.config.width / (
            self.config.x_range[1] - self.config.x_range[0]
        )
        self._z_scale = self.config.height / (
            self.config.z_range[1] - self.config.z_range[0]
        )

    def project_to_world(
        self,
        track: TrackedObject,
        depth: DepthEstimate,
        fps: float = 30.0,
    ) -> BEVObject:
        """
        Project tracked object to world coordinates.

        Args:
            track: Tracked object with image coordinates
            depth: Depth estimate for the object
            fps: Frame rate for velocity conversion

        Returns:
            BEVObject in world coordinates
        """
        # Image center point
        u, v = track.center
        Z = depth.distance_m

        # Project to world coordinates (camera-centric)
        X = (u - self.camera.cx) * Z / self.camera.fx
        # Y = (v - self.camera.cy) * Z / self.camera.fy  # Not used for BEV

        # Get object dimensions
        dims = self.OBJECT_DIMENSIONS.get(
            track.class_name.lower(),
            self.OBJECT_DIMENSIONS["default"]
        )
        width_m, length_m = dims

        # Convert pixel velocity to world velocity (approximate)
        # This is a simplification - proper ego-motion compensation would be needed
        vx_px, vy_px = track.velocity
        # Scale by depth (further objects move slower in pixels for same world speed)
        vel_scale = Z / self.camera.fx
        velocity_x = vx_px * vel_scale * fps  # m/s lateral
        velocity_z = -vy_px * vel_scale * fps  # m/s forward (flip sign)

        return BEVObject(
            track_id=track.track_id,
            class_name=track.class_name,
            world_x=X,
            world_z=Z,
            width_m=width_m,
            length_m=length_m,
            heading=0.0,  # Assume facing forward (could be refined)
            velocity_x=velocity_x,
            velocity_z=velocity_z,
        )

    def world_to_bev(self, world_x: float, world_z: float) -> Tuple[int, int]:
        """Convert world coordinates to BEV pixel coordinates."""
        bev_x = int(self.config.width / 2 + world_x * self._x_scale)
        bev_y = int(
            self.config.height -
            (world_z - self.config.z_range[0]) * self._z_scale
        )
        return (bev_x, bev_y)

    def meters_to_pixels(self, meters: float, axis: str = 'x') -> int:
        """Convert meters to BEV pixels."""
        if axis == 'x':
            return int(meters * self._x_scale)
        else:
            return int(meters * self._z_scale)

    def render(
        self,
        tracked_objects: List[TrackedObject],
        depth_estimates: Dict[int, DepthEstimate],
        threat_assessments: Optional[List[ThreatAssessment]] = None,
        fps: float = 30.0,
    ) -> np.ndarray:
        """
        Render Bird's Eye View image.

        Args:
            tracked_objects: List of tracked objects
            depth_estimates: Depth estimates by track_id
            threat_assessments: Optional threat assessments
            fps: Frame rate for velocity calculation

        Returns:
            BEV image as numpy array (BGR)
        """
        # Create canvas
        bev = np.full(
            (self.config.height, self.config.width, 3),
            self.config.background_color,
            dtype=np.uint8,
        )

        # Draw grid
        if self.config.show_grid:
            self._draw_grid(bev)

        # Draw danger zones
        if self.config.show_danger_zones:
            self._draw_danger_zones(bev)

        # Build threat lookup
        threat_lookup: Dict[int, ThreatAssessment] = {}
        if threat_assessments:
            threat_lookup = {a.track_id: a for a in threat_assessments}

        # Project and draw objects
        bev_objects: List[BEVObject] = []
        for track in tracked_objects:
            if track.track_id not in depth_estimates:
                continue

            depth = depth_estimates[track.track_id]
            bev_obj = self.project_to_world(track, depth, fps)

            # Add threat level if available
            if track.track_id in threat_lookup:
                bev_obj.threat_level = threat_lookup[track.track_id].threat_level

            bev_objects.append(bev_obj)

        # Draw trajectories first (behind objects)
        if self.config.show_trajectories:
            for bev_obj in bev_objects:
                self._draw_trajectory(bev, bev_obj)

        # Draw objects
        for bev_obj in bev_objects:
            self._draw_object(bev, bev_obj)

        # Draw ego vehicle last (on top)
        if self.config.show_ego:
            self._draw_ego(bev)

        # Draw legend
        self._draw_legend(bev, len(bev_objects))

        return bev

    def _draw_grid(self, bev: np.ndarray):
        """Draw distance grid lines."""
        spacing = self.config.grid_spacing_m

        # Horizontal lines (distance markers)
        for z in np.arange(0, self.config.z_range[1], spacing):
            _, y = self.world_to_bev(0, z)
            if 0 <= y < self.config.height:
                cv2.line(
                    bev,
                    (0, y),
                    (self.config.width, y),
                    self.config.grid_color,
                    1,
                )
                # Distance label
                cv2.putText(
                    bev,
                    f"{int(z)}m",
                    (5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (150, 150, 150),
                    1,
                )

        # Vertical center line
        center_x = self.config.width // 2
        cv2.line(
            bev,
            (center_x, 0),
            (center_x, self.config.height),
            self.config.grid_color,
            1,
        )

    def _draw_danger_zones(self, bev: np.ndarray):
        """Draw colored danger zones."""
        zones = [
            (5.0, (40, 40, 80)),    # Critical zone (dark red tint)
            (15.0, (40, 50, 60)),   # Warning zone (dark orange tint)
        ]

        for distance, color in zones:
            _, y = self.world_to_bev(0, distance)
            if 0 <= y < self.config.height:
                overlay = bev.copy()
                cv2.rectangle(
                    overlay,
                    (0, y),
                    (self.config.width, self.config.height),
                    color,
                    -1,
                )
                cv2.addWeighted(overlay, 0.3, bev, 0.7, 0, bev)

    def _draw_ego(self, bev: np.ndarray):
        """Draw ego vehicle representation."""
        ego_x, ego_y = self.world_to_bev(0, 0)

        # Ego dimensions in pixels
        ego_w = self.meters_to_pixels(self.config.ego_width_m, 'x')
        ego_l = self.meters_to_pixels(self.config.ego_length_m, 'z')

        # Draw ego rectangle
        pts = np.array([
            [ego_x - ego_w // 2, ego_y],
            [ego_x + ego_w // 2, ego_y],
            [ego_x + ego_w // 2, ego_y + ego_l],
            [ego_x - ego_w // 2, ego_y + ego_l],
        ], np.int32)

        cv2.fillPoly(bev, [pts], self.config.ego_color)
        cv2.polylines(bev, [pts], True, (255, 255, 255), 2)

        # Draw direction arrow
        cv2.arrowedLine(
            bev,
            (ego_x, ego_y + ego_l // 2),
            (ego_x, ego_y - 20),
            (255, 255, 255),
            2,
            tipLength=0.3,
        )

    def _draw_object(self, bev: np.ndarray, obj: BEVObject):
        """Draw a single object on BEV."""
        bev_x, bev_y = self.world_to_bev(obj.world_x, obj.world_z)

        # Skip if outside bounds
        if not (0 <= bev_x < self.config.width and 0 <= bev_y < self.config.height):
            return

        # Get color based on threat level
        if obj.threat_level:
            color = self.THREAT_COLORS.get(obj.threat_level, (0, 255, 0))
        else:
            color = (0, 255, 255)  # Default yellow

        # Object dimensions in pixels
        obj_w = max(self.meters_to_pixels(obj.width_m, 'x'), 8)
        obj_l = max(self.meters_to_pixels(obj.length_m, 'z'), 8)

        # Draw object rectangle
        pts = np.array([
            [bev_x - obj_w // 2, bev_y - obj_l // 2],
            [bev_x + obj_w // 2, bev_y - obj_l // 2],
            [bev_x + obj_w // 2, bev_y + obj_l // 2],
            [bev_x - obj_w // 2, bev_y + obj_l // 2],
        ], np.int32)

        cv2.fillPoly(bev, [pts], color)
        cv2.polylines(bev, [pts], True, (255, 255, 255), 1)

        # Draw track ID
        cv2.putText(
            bev,
            f"#{obj.track_id}",
            (bev_x - 10, bev_y - obj_l // 2 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )

        # Draw velocity vector
        if abs(obj.velocity_x) > 0.5 or abs(obj.velocity_z) > 0.5:
            vel_scale = 5  # Scale velocity for visualization
            end_x = bev_x + int(obj.velocity_x * vel_scale)
            end_y = bev_y - int(obj.velocity_z * vel_scale)  # Flip Z
            cv2.arrowedLine(
                bev,
                (bev_x, bev_y),
                (end_x, end_y),
                (255, 255, 255),
                2,
                tipLength=0.3,
            )

    def _draw_trajectory(self, bev: np.ndarray, obj: BEVObject):
        """Draw predicted trajectory for object."""
        # Simple linear prediction
        prediction_steps = 10
        dt = 0.5  # seconds per step

        points = []
        x, z = obj.world_x, obj.world_z

        for i in range(prediction_steps):
            x += obj.velocity_x * dt
            z += obj.velocity_z * dt

            bev_x, bev_y = self.world_to_bev(x, z)
            if 0 <= bev_x < self.config.width and 0 <= bev_y < self.config.height:
                points.append((bev_x, bev_y))

        # Draw trajectory as fading dots
        for i, (px, py) in enumerate(points):
            alpha = 1.0 - (i / prediction_steps)
            color = tuple(int(c * alpha) for c in self.config.trajectory_color)
            cv2.circle(bev, (px, py), 3, color, -1)

    def _draw_legend(self, bev: np.ndarray, object_count: int):
        """Draw legend and info."""
        # Info box
        cv2.rectangle(bev, (5, 5), (120, 80), (60, 60, 60), -1)
        cv2.rectangle(bev, (5, 5), (120, 80), (100, 100, 100), 1)

        cv2.putText(
            bev,
            "BIRD'S EYE VIEW",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            bev,
            f"Objects: {object_count}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1,
        )
        cv2.putText(
            bev,
            f"Range: {int(self.config.z_range[1])}m",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1,
        )


def create_side_by_side(
    camera_view: np.ndarray,
    bev_view: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """
    Create side-by-side visualization of camera and BEV views.

    Args:
        camera_view: Camera perspective image
        bev_view: Bird's eye view image
        scale: Scale factor for output

    Returns:
        Combined image
    """
    # Resize BEV to match camera height
    cam_h, cam_w = camera_view.shape[:2]
    bev_h, bev_w = bev_view.shape[:2]

    # Scale BEV to match camera height
    scale_factor = cam_h / bev_h
    new_bev_w = int(bev_w * scale_factor)
    bev_resized = cv2.resize(bev_view, (new_bev_w, cam_h))

    # Combine horizontally
    combined = np.hstack([camera_view, bev_resized])

    # Apply overall scale
    if scale != 1.0:
        new_w = int(combined.shape[1] * scale)
        new_h = int(combined.shape[0] * scale)
        combined = cv2.resize(combined, (new_w, new_h))

    return combined
