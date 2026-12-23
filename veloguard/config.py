"""
Configuration module for VeloGuard-Sim.

Contains camera intrinsics, object size priors, and system constants
for monocular depth estimation using the pinhole camera model.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional


@dataclass
class CameraConfig:
    """
    Pinhole camera intrinsic parameters.

    The pinhole camera model projects 3D world points to 2D image coordinates:
        x_img = f_x * (X / Z) + c_x
        y_img = f_y * (Y / Z) + c_y

    Rearranging for depth estimation:
        Z = f_x * W_real / w_pixels  (using width)
        Z = f_y * H_real / h_pixels  (using height)

    Attributes:
        image_width: Image width in pixels
        image_height: Image height in pixels
        focal_length_mm: Physical focal length in millimeters
        sensor_width_mm: Camera sensor width in millimeters
        sensor_height_mm: Camera sensor height in millimeters
        fx: Focal length in pixels (x-axis), computed from physical params
        fy: Focal length in pixels (y-axis), computed from physical params
        cx: Principal point x-coordinate (typically image center)
        cy: Principal point y-coordinate (typically image center)
    """
    image_width: int = 1920
    image_height: int = 1080
    focal_length_mm: float = 4.0  # Typical automotive camera
    sensor_width_mm: float = 6.17  # 1/2.3" sensor common in dashcams
    sensor_height_mm: float = 4.55

    # Computed focal lengths in pixels (set in __post_init__)
    fx: float = field(init=False)
    fy: float = field(init=False)
    cx: float = field(init=False)
    cy: float = field(init=False)

    def __post_init__(self):
        """Compute pixel focal lengths from physical parameters."""
        # fx = (focal_length_mm / sensor_width_mm) * image_width
        self.fx = (self.focal_length_mm / self.sensor_width_mm) * self.image_width
        self.fy = (self.focal_length_mm / self.sensor_height_mm) * self.image_height
        # Principal point at image center (standard assumption)
        self.cx = self.image_width / 2.0
        self.cy = self.image_height / 2.0

    @classmethod
    def from_focal_pixels(
        cls,
        image_width: int,
        image_height: int,
        fx: float,
        fy: Optional[float] = None,
        cx: Optional[float] = None,
        cy: Optional[float] = None,
    ) -> "CameraConfig":
        """
        Create config directly from pixel focal lengths.

        Args:
            image_width: Image width in pixels
            image_height: Image height in pixels
            fx: Focal length in pixels (x-axis)
            fy: Focal length in pixels (y-axis), defaults to fx
            cx: Principal point x, defaults to image_width/2
            cy: Principal point y, defaults to image_height/2
        """
        config = cls(image_width=image_width, image_height=image_height)
        config.fx = fx
        config.fy = fy if fy is not None else fx
        config.cx = cx if cx is not None else image_width / 2.0
        config.cy = cy if cy is not None else image_height / 2.0
        return config

    def get_intrinsic_matrix(self) -> "list[list[float]]":
        """
        Return 3x3 camera intrinsic matrix K.

        K = [[fx,  0, cx],
             [ 0, fy, cy],
             [ 0,  0,  1]]
        """
        return [
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ]


@dataclass
class ObjectPriors:
    """
    Known real-world dimensions for common object classes.

    These priors enable monocular depth estimation by comparing
    detected bounding box sizes to expected real-world dimensions.

    Dimensions are in meters. Format: (width, height)
    - Width: Lateral dimension (left-right in camera view)
    - Height: Vertical dimension

    Sources: ISO standards, automotive industry averages, traffic regulations.
    """

    # Vehicle dimensions (width, height) in meters
    VEHICLES: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "car": (1.8, 1.5),           # Average sedan/hatchback
        "truck": (2.5, 3.5),          # Semi-truck/lorry
        "bus": (2.55, 3.2),           # Standard city bus
        "motorcycle": (0.8, 1.2),     # Sport/standard motorcycle
        "bicycle": (0.6, 1.1),        # Adult bicycle
    })

    # Pedestrian dimensions
    PEDESTRIANS: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "person": (0.5, 1.7),         # Average adult
    })

    # Traffic infrastructure
    TRAFFIC: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "traffic light": (0.3, 1.0),  # Standard signal head
        "stop sign": (0.75, 0.75),    # US standard octagonal
        "fire hydrant": (0.4, 0.6),   # Standard fire hydrant
    })

    # Animals (relevant for rural/suburban driving)
    ANIMALS: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "dog": (0.5, 0.6),
        "cat": (0.3, 0.3),
        "horse": (2.4, 1.6),
        "cow": (2.0, 1.5),
        "sheep": (0.7, 0.8),
    })

    # User-supplied priors for classes not covered above (see add_prior)
    CUSTOM: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def get_dimensions(self, class_name: str) -> Optional[Tuple[float, float]]:
        """
        Get (width, height) for a class, searching all categories.

        Args:
            class_name: Object class name (e.g., 'car', 'person')

        Returns:
            Tuple of (width_m, height_m) or None if unknown
        """
        class_name = class_name.lower()

        for category in [self.VEHICLES, self.PEDESTRIANS, self.TRAFFIC,
                         self.ANIMALS, self.CUSTOM]:
            if class_name in category:
                return category[class_name]

        return None

    def add_prior(self, class_name: str, width_m: float, height_m: float) -> None:
        """
        Add or override the real-world dimensions for a class.

        Overrides land in whichever category already holds the class, so an
        override for 'car' replaces the VEHICLES entry rather than shadowing it.
        Unknown classes are added to a CUSTOM category.

        Args:
            class_name: Object class name (e.g., 'car', 'person')
            width_m: Lateral dimension in meters
            height_m: Vertical dimension in meters
        """
        class_name = class_name.lower()
        dims = (float(width_m), float(height_m))

        for category in [self.VEHICLES, self.PEDESTRIANS, self.TRAFFIC, self.ANIMALS]:
            if class_name in category:
                category[class_name] = dims
                return

        self.CUSTOM[class_name] = dims

    def get_width(self, class_name: str, default: float = 1.0) -> float:
        """Get object width in meters."""
        dims = self.get_dimensions(class_name)
        return dims[0] if dims else default

    def get_height(self, class_name: str, default: float = 1.0) -> float:
        """Get object height in meters."""
        dims = self.get_dimensions(class_name)
        return dims[1] if dims else default


# COCO class names (80 classes) - used by YOLO models
COCO_CLASSES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

# Subset of classes relevant for driving scenarios
DRIVING_CLASSES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "bus", "train", "truck",
    "traffic light", "fire hydrant", "stop sign", "dog", "cat", "horse",
    "sheep", "cow",
)


# Default configurations for common scenarios
DEFAULT_DASHCAM_CONFIG = CameraConfig(
    image_width=1920,
    image_height=1080,
    focal_length_mm=2.8,
    sensor_width_mm=6.17,
    sensor_height_mm=4.55,
)

DEFAULT_SIMULATION_CONFIG = CameraConfig(
    image_width=1280,
    image_height=720,
    focal_length_mm=4.0,
    sensor_width_mm=6.17,
    sensor_height_mm=4.55,
)
