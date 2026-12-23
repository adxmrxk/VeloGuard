"""
Camera calibration for ground-plane geometry.

Two things have to be known before any of the traversability maths works:

1. **Intrinsics** - focal length, principal point and lens distortion. The
   ESP32-CAM has noticeable barrel distortion; leaving it uncorrected bends
   straight floor edges and wrecks the ground projection.
2. **Extrinsics relative to the ground** - how high the camera sits and how far
   it is tilted down. Without these, a pixel cannot be turned into a distance.

Intrinsics come from the usual chessboard routine. Extrinsics can either be
measured with a ruler or, far more accurately, solved by placing the same
chessboard flat on the floor in front of the robot.

Coordinate convention
---------------------
World/robot frame is right-handed with the origin on the ground directly
beneath the camera:

    X - right
    Y - forward (the direction the robot drives)
    Z - up

Camera frame is the OpenCV convention: x right, y down, z along the optical
axis. Pitch is the downward tilt of the optical axis, so pitch=0 looks at the
horizon and pitch=90 looks straight down.
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import yaml


@dataclass
class CameraCalibration:
    """Intrinsics plus the camera's pose above the ground plane."""

    # Intrinsics (pixels)
    fx: float
    fy: float
    cx: float
    cy: float

    # Image size the intrinsics were solved at
    image_width: int
    image_height: int

    # Lens distortion: (k1, k2, p1, p2, k3)
    dist_coeffs: Tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)

    # Pose relative to the ground plane
    height_m: float = 0.08          # camera height above the floor
    pitch_deg: float = 0.0          # downward tilt of the optical axis

    # Provenance, so a calibration file can be judged later
    rms_reproj_error: Optional[float] = None
    num_images: Optional[int] = None
    notes: str = ""

    @property
    def camera_matrix(self) -> np.ndarray:
        """3x3 intrinsic matrix K."""
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    @property
    def distortion(self) -> np.ndarray:
        """Distortion coefficients as OpenCV wants them."""
        return np.array(self.dist_coeffs, dtype=np.float64).reshape(-1, 1)

    @property
    def pitch_rad(self) -> float:
        return float(np.radians(self.pitch_deg))

    def scaled_to(self, width: int, height: int) -> "CameraCalibration":
        """
        Return a copy rescaled to a different image size.

        Intrinsics are in pixels, so streaming at a lower resolution than you
        calibrated at makes them wrong. Distortion coefficients are normalised
        and carry over unchanged.
        """
        if width == self.image_width and height == self.image_height:
            return self

        sx = width / self.image_width
        sy = height / self.image_height

        return CameraCalibration(
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            image_width=width,
            image_height=height,
            dist_coeffs=self.dist_coeffs,
            height_m=self.height_m,
            pitch_deg=self.pitch_deg,
            rms_reproj_error=self.rms_reproj_error,
            num_images=self.num_images,
            notes=self.notes,
        )

    def undistort(self, image: np.ndarray) -> np.ndarray:
        """Remove lens distortion from an image."""
        calib = self.scaled_to(image.shape[1], image.shape[0])
        return cv2.undistort(image, calib.camera_matrix, calib.distortion)

    def save(self, path) -> Path:
        """Write calibration to YAML."""
        path = Path(path)
        data = asdict(self)
        data["dist_coeffs"] = list(self.dist_coeffs)
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> "CameraCalibration":
        """Read calibration from YAML."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        data["dist_coeffs"] = tuple(data.get("dist_coeffs", (0.0,) * 5))
        return cls(**data)

    @classmethod
    def from_fov(
        cls,
        image_width: int,
        image_height: int,
        horizontal_fov_deg: float,
        height_m: float = 0.08,
        pitch_deg: float = 0.0,
    ) -> "CameraCalibration":
        """
        Rough calibration from a datasheet field of view.

        Useful to get moving before running a proper chessboard calibration,
        but it assumes zero distortion and a centred principal point, so the
        geometry will be approximate. Not a substitute for calibrating.
        """
        fx = (image_width / 2.0) / np.tan(np.radians(horizontal_fov_deg) / 2.0)
        return cls(
            fx=float(fx),
            fy=float(fx),  # assume square pixels
            cx=image_width / 2.0,
            cy=image_height / 2.0,
            image_width=image_width,
            image_height=image_height,
            height_m=height_m,
            pitch_deg=pitch_deg,
            notes=f"Approximate, from {horizontal_fov_deg} deg horizontal FOV",
        )


class ChessboardCalibrator:
    """
    Solves camera intrinsics from views of a chessboard.

    Print a chessboard, measure one square with a ruler, then capture ~15
    views from different angles and distances filling different parts of the
    frame. `pattern_size` counts *interior* corners, so the common 10x7-square
    board is (9, 6).
    """

    def __init__(
        self,
        pattern_size: Tuple[int, int] = (9, 6),
        square_size_m: float = 0.025,
    ):
        self.pattern_size = pattern_size
        self.square_size_m = square_size_m

        self._object_points: List[np.ndarray] = []
        self._image_points: List[np.ndarray] = []
        self._image_size: Optional[Tuple[int, int]] = None

        # One flat board: (0,0,0), (1,0,0)... scaled to real square size
        grid = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
        grid[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
        self._template = grid * square_size_m

    @property
    def num_captured(self) -> int:
        return len(self._image_points)

    def find_corners(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Locate chessboard corners, refined to sub-pixel. None if not found."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

        found, corners = cv2.findChessboardCorners(
            gray,
            self.pattern_size,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if not found:
            return None

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

    def add_image(self, image: np.ndarray) -> bool:
        """Add one view. Returns False if the board was not visible."""
        corners = self.find_corners(image)
        if corners is None:
            return False

        self._image_size = (image.shape[1], image.shape[0])
        self._object_points.append(self._template.copy())
        self._image_points.append(corners)
        return True

    def calibrate(self, height_m: float = 0.08, pitch_deg: float = 0.0) -> CameraCalibration:
        """
        Solve intrinsics from the captured views.

        Raises:
            ValueError: if too few usable views were added.
        """
        if self.num_captured < 3:
            raise ValueError(
                f"Need at least 3 chessboard views, got {self.num_captured}. "
                f"Capture more images with the board clearly visible."
            )

        rms, K, dist, _, _ = cv2.calibrateCamera(
            self._object_points,
            self._image_points,
            self._image_size,
            None,
            None,
        )

        return CameraCalibration(
            fx=float(K[0, 0]),
            fy=float(K[1, 1]),
            cx=float(K[0, 2]),
            cy=float(K[1, 2]),
            image_width=self._image_size[0],
            image_height=self._image_size[1],
            dist_coeffs=tuple(float(c) for c in dist.ravel()[:5]),
            height_m=height_m,
            pitch_deg=pitch_deg,
            rms_reproj_error=float(rms),
            num_images=self.num_captured,
            notes=f"Chessboard {self.pattern_size}, {self.square_size_m*1000:.0f}mm squares",
        )

    def solve_ground_pose(
        self,
        image: np.ndarray,
        calibration: CameraCalibration,
    ) -> Tuple[float, float]:
        """
        Solve camera height and pitch from a chessboard lying flat on the floor.

        Far more accurate than measuring with a ruler, and it is the same board
        you already printed. Place it flat on the ground in front of the robot
        with the long axis running left-right.

        Returns:
            (height_m, pitch_deg)

        Raises:
            ValueError: if the board is not found in the image.
        """
        corners = self.find_corners(image)
        if corners is None:
            raise ValueError(
                "Chessboard not found. Ensure the whole board is visible, "
                "flat on the floor, and evenly lit."
            )

        calib = calibration.scaled_to(image.shape[1], image.shape[0])
        ok, rvec, tvec = cv2.solvePnP(
            self._template,
            corners,
            calib.camera_matrix,
            calib.distortion,
        )
        if not ok:
            raise ValueError("solvePnP failed to recover the board pose.")

        R, _ = cv2.Rodrigues(rvec)

        # Board sits on the floor, so its plane normal is the ground normal.
        # In camera coords the board's local +Z maps to R[:, 2].
        normal_cam = R[:, 2]

        # Camera height is the perpendicular distance from the camera centre
        # to the board plane.
        height = abs(float(normal_cam @ tvec.ravel()))

        # Pitch is the angle between the optical axis (camera +z) and the
        # ground plane: 0 means looking at the horizon.
        n = normal_cam / np.linalg.norm(normal_cam)
        cos_to_normal = abs(float(n[2]))
        pitch = float(np.degrees(np.arcsin(np.clip(cos_to_normal, -1.0, 1.0))))

        return height, pitch
