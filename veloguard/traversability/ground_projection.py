"""
Ground-plane projection: pixels <-> metres.

Everything here rests on one assumption: **the ground is flat**. Under that
assumption a pixel below the horizon corresponds to exactly one point on the
floor, so the image can be turned into a metric top-down view without any
depth sensor.

That assumption is also the useful part. Where the world *disagrees* with the
flat-ground model - an obstacle sticking up, a step dropping away - the
projection goes wrong in characteristic ways, and that disagreement is the
signal the hazard detection is built on.

See `calibration.py` for the coordinate convention. In short: X right,
Y forward, Z up, origin on the floor directly below the camera.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .calibration import CameraCalibration


class GroundPlane:
    """
    Maps image pixels to floor coordinates and back.

    Args:
        calibration: Camera intrinsics and pose above the floor.
        image_size: (width, height) of the frames being processed. Defaults to
            the size the calibration was solved at.
    """

    def __init__(
        self,
        calibration: CameraCalibration,
        image_size: Optional[Tuple[int, int]] = None,
    ):
        if image_size is not None:
            calibration = calibration.scaled_to(*image_size)

        self.calib = calibration
        self.width = calibration.image_width
        self.height = calibration.image_height

        # Camera basis expressed in world axes, for pitch theta downward:
        #   e_x (image right)  = ( 1,       0,       0     )
        #   e_y (image down)   = ( 0, -sin(t), -cos(t)     )
        #   e_z (optical axis) = ( 0,  cos(t), -sin(t)     )
        # These are orthonormal; getting the sign of e_y wrong still gives the
        # right answer at pitch=0, which makes the error easy to miss.
        theta = calibration.pitch_rad
        self._sin_t = float(np.sin(theta))
        self._cos_t = float(np.cos(theta))
        self._h = float(calibration.height_m)

    # ------------------------------------------------------------------
    # Core projection
    # ------------------------------------------------------------------

    def pixel_to_ground(
        self,
        u: np.ndarray,
        v: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Project image pixels onto the floor.

        Args:
            u, v: Pixel coordinates. Scalars or arrays of matching shape.

        Returns:
            (x, y, valid) where x is metres right, y is metres forward, and
            valid marks the rays that actually intersect the floor in front of
            the camera. Rays at or above the horizon are marked invalid and
            their coordinates are meaningless.
        """
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)

        # Ray direction through the pixel, in camera coordinates
        dx = (u - self.calib.cx) / self.calib.fx
        dy = (v - self.calib.cy) / self.calib.fy
        dz = np.ones_like(dx)

        # Descent rate of the ray in world Z. Positive means heading floorward.
        denom = dy * self._cos_t + dz * self._sin_t

        # At or above the horizon the ray never reaches the floor.
        valid = denom > 1e-9
        safe_denom = np.where(valid, denom, 1.0)

        t = self._h / safe_denom

        x = t * dx
        y = t * (dz * self._cos_t - dy * self._sin_t)

        # Behind the camera is not in front of it.
        valid = valid & (y > 0)

        return x, y, valid

    def ground_to_pixel(
        self,
        x: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Project floor coordinates back into the image.

        Args:
            x: Metres right of the camera. y: Metres forward.

        Returns:
            (u, v, valid) with valid marking points that fall in front of the
            camera. Points may still lie outside the image bounds.
        """
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        # Floor point relative to the camera centre, rotated into camera axes
        xc = x
        yc = self._h * self._cos_t - y * self._sin_t
        zc = y * self._cos_t + self._h * self._sin_t

        valid = zc > 1e-9
        safe_zc = np.where(valid, zc, 1.0)

        u = self.calib.fx * xc / safe_zc + self.calib.cx
        v = self.calib.fy * yc / safe_zc + self.calib.cy

        return u, v, valid

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------

    def horizon_v(self) -> float:
        """
        Image row of the horizon.

        Pixels above this never meet the floor, so they can be skipped. With
        the camera level this is simply the principal point row.
        """
        if abs(self._cos_t) < 1e-9:
            return -np.inf  # looking straight down; the whole frame is floor
        return float(self.calib.cy - self.calib.fy * (self._sin_t / self._cos_t))

    def distance_for_row(self, v: float) -> Optional[float]:
        """Forward distance in metres to the floor point at image row v (centre column)."""
        _, y, valid = self.pixel_to_ground(np.array(self.calib.cx), np.array(v))
        return float(y) if bool(valid) else None

    def row_for_distance(self, y_m: float) -> Optional[float]:
        """Image row where a floor point `y_m` metres ahead appears."""
        _, v, valid = self.ground_to_pixel(np.array(0.0), np.array(y_m))
        return float(v) if bool(valid) else None

    def min_distance_for_width(self, half_width_m: float) -> Optional[float]:
        """
        Nearest distance at which the camera sees a corridor this wide.

        The near field is a narrow wedge: close to the robot the camera covers
        only a few centimetres laterally, so ground just ahead and slightly to
        the side is not merely unobserved but *unobservable*. A costmap whose
        `y_min` sits inside that wedge will always report the corridor blocked
        by unknown cells, however clear the floor actually is.

        Use this to choose `CostmapConfig.y_min`, passing the robot's
        half-width plus a little margin.

        Args:
            half_width_m: Half the corridor width that must be visible.

        Returns:
            Distance in metres, or None if the camera never sees that width
            within the image.
        """
        # Walk out from the bottom of the frame until both image edges of the
        # required corridor fall inside the picture.
        for row in range(self.height - 1, -1, -1):
            y = self.distance_for_row(float(row))
            if y is None:
                continue

            u_left, _, ok_l = self.ground_to_pixel(np.array(-half_width_m), np.array(y))
            u_right, _, ok_r = self.ground_to_pixel(np.array(half_width_m), np.array(y))

            if bool(ok_l) and bool(ok_r) and 0 <= float(u_left) and float(u_right) < self.width:
                return y

        return None

    # ------------------------------------------------------------------
    # Bird's eye view
    # ------------------------------------------------------------------

    def bev_homography(
        self,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        out_size: Tuple[int, int],
    ) -> np.ndarray:
        """
        Homography warping the image into a metric top-down view.

        Args:
            x_range: (left, right) metres to cover.
            y_range: (near, far) metres ahead to cover.
            out_size: (width, height) of the output image in pixels.

        Returns:
            3x3 matrix for cv2.warpPerspective.
        """
        out_w, out_h = out_size
        x0, x1 = x_range
        y0, y1 = y_range

        # Four floor points and where they land in the output. Output rows run
        # top=far to bottom=near, which is how a top-down view reads.
        corners_world = np.array([
            [x0, y1], [x1, y1],
            [x1, y0], [x0, y0],
        ], dtype=np.float64)

        dst = np.array([
            [0, 0], [out_w - 1, 0],
            [out_w - 1, out_h - 1], [0, out_h - 1],
        ], dtype=np.float32)

        u, v, valid = self.ground_to_pixel(corners_world[:, 0], corners_world[:, 1])
        if not np.all(valid):
            raise ValueError(
                "Requested BEV area includes ground that is not in front of "
                "the camera. Reduce y_range or lower the far limit."
            )

        src = np.stack([u, v], axis=1).astype(np.float32)
        return cv2.getPerspectiveTransform(src, dst)

    def warp_to_bev(
        self,
        image: np.ndarray,
        x_range: Tuple[float, float] = (-1.0, 1.0),
        y_range: Tuple[float, float] = (0.15, 2.0),
        out_size: Tuple[int, int] = (200, 300),
    ) -> np.ndarray:
        """
        Warp an image (or a single-channel mask) into a metric top-down view.

        Anything genuinely lying flat on the floor keeps its true shape and
        scale. Anything standing up smears outward along its viewing ray,
        which is itself a usable obstacle cue.
        """
        H = self.bev_homography(x_range, y_range, out_size)
        return cv2.warpPerspective(
            image, H, out_size,
            flags=cv2.INTER_NEAREST if image.ndim == 2 else cv2.INTER_LINEAR,
        )


@dataclass
class FreeSpaceBoundary:
    """
    The nearest non-floor pixel in each image column, projected to the floor.

    This is the core output of the geometric stage. For every column of the
    image it answers "how far can I see clear floor before something
    interrupts it?" - and crucially it does not care *what* interrupted it.
    A wall, a chair, a cable, a step down, a spill: all of them end the floor,
    and all of them produce a boundary here.
    """

    columns: np.ndarray      # (N,) image columns sampled
    rows: np.ndarray         # (N,) image row where floor ends in that column
    x: np.ndarray            # (N,) floor X in metres
    y: np.ndarray            # (N,) floor Y in metres (forward distance)
    valid: np.ndarray        # (N,) bool - False where the projection is unusable
    reached_horizon: np.ndarray  # (N,) bool - clear floor all the way up

    @property
    def num_columns(self) -> int:
        return len(self.columns)

    def min_distance(self) -> Optional[float]:
        """Closest obstruction across all columns, in metres."""
        usable = self.valid & ~self.reached_horizon
        return float(np.min(self.y[usable])) if np.any(usable) else None

    def as_points(self) -> np.ndarray:
        """Valid boundary points as an (M, 2) array of (x, y) in metres."""
        return np.stack([self.x[self.valid], self.y[self.valid]], axis=1)


def extract_free_space(
    floor_mask: np.ndarray,
    ground: GroundPlane,
    column_step: int = 4,
    min_run: int = 3,
    max_distance_m: float = 4.0,
    min_obstacle_columns: int = 3,
) -> FreeSpaceBoundary:
    """
    Trace the floor boundary up each column and project it onto the ground.

    Scanning upward from the bottom of the frame, the first sustained run of
    non-floor pixels marks where drivable ground ends in that column.

    Args:
        floor_mask: (H, W) boolean or uint8 mask, True/255 where the pixel is
            believed to be safe floor.
        ground: Ground-plane projector.
        column_step: Sample every Nth column. Keeps this cheap; the boundary is
            smooth enough that every column is wasted work.
        min_run: Consecutive non-floor pixels needed to count as a real edge,
            which rejects speckle without needing a full morphological clean.
        max_distance_m: Clamp reported distances. Beyond a few metres a
            floor-level camera has almost no vertical resolution, so the
            numbers stop meaning anything.
        min_obstacle_columns: Minimum width, in sampled columns, before an
            obstruction is believed. Real hazards span several columns; a
            speckle of misclassified pixels does not, and without this one
            noisy column puts a phantom obstacle in the robot's path. With the
            default column_step of 4, three columns is about 12 px. Set to 0
            or 1 to disable.

    Returns:
        FreeSpaceBoundary with one entry per sampled column.
    """
    mask = np.asarray(floor_mask)
    if mask.dtype != bool:
        mask = mask > 127 if mask.dtype == np.uint8 else mask.astype(bool)

    h, w = mask.shape[:2]
    columns = np.arange(0, w, column_step)

    # Above the horizon there is no floor to find, so stop the scan there.
    horizon = ground.horizon_v()
    top_limit = int(np.clip(np.ceil(horizon), 0, h - 1)) if np.isfinite(horizon) else 0

    rows = np.full(len(columns), float(top_limit))
    reached_horizon = np.ones(len(columns), dtype=bool)

    for i, col in enumerate(columns):
        column = mask[:, col]
        run = 0
        # Walk up from the bottom of the image toward the horizon
        for row in range(h - 1, top_limit - 1, -1):
            if column[row]:
                run = 0
            else:
                run += 1
                if run >= min_run:
                    # Boundary is the lowest pixel of this non-floor run
                    rows[i] = row + run - 1
                    reached_horizon[i] = False
                    break

    # Reject obstructions too narrow to be real. A genuine hazard spans several
    # adjacent columns; a speckle of misclassified pixels does not, and left
    # alone a single bad column becomes a phantom obstacle directly ahead.
    #
    # This is a run-length test rather than a median filter on purpose: a
    # median pads at the array edges, so a bad column in the leftmost or
    # rightmost position replicates itself and survives.
    if min_obstacle_columns > 1 and len(rows):
        blocked = ~reached_horizon
        start = None
        for i in range(len(blocked) + 1):
            if i < len(blocked) and blocked[i]:
                if start is None:
                    start = i
            elif start is not None:
                if i - start < min_obstacle_columns:
                    # Too narrow to trust: treat these columns as clear floor.
                    reached_horizon[start:i] = True
                    rows[start:i] = float(top_limit)
                start = None

    x, y, valid = ground.pixel_to_ground(columns.astype(np.float64), rows)

    # Clamp rather than discard: a far boundary is still evidence of free
    # space, it just stops being a precise measurement.
    y = np.minimum(y, max_distance_m)

    return FreeSpaceBoundary(
        columns=columns,
        rows=rows,
        x=x,
        y=y,
        valid=valid,
        reached_horizon=reached_horizon,
    )
