"""
Segmentation Module for VeloGuard
==================================

Provides semantic and instance segmentation capabilities using multiple backends:
- YOLO-Seg for real-time instance segmentation
- SAM (Segment Anything Model) for zero-shot segmentation
- Custom semantic segmentation for land cover / terrain classification

Designed for both automotive perception and geospatial/remote sensing applications.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict, Tuple, Union, Any
import numpy as np
import cv2
import logging

logger = logging.getLogger(__name__)


class SegmentationType(Enum):
    """Types of segmentation supported."""
    SEMANTIC = "semantic"       # Per-pixel class labels
    INSTANCE = "instance"       # Individual object masks
    PANOPTIC = "panoptic"       # Combined semantic + instance


@dataclass
class SegmentationMask:
    """Represents a single segmentation mask."""
    mask: np.ndarray                    # Binary mask (H, W) or (H, W, 1)
    class_id: int                       # Class ID
    class_name: str                     # Human-readable class name
    confidence: float                   # Prediction confidence
    instance_id: Optional[int] = None   # Instance ID (for instance segmentation)
    bbox: Optional[Tuple[int, int, int, int]] = None  # x1, y1, x2, y2
    area_pixels: int = 0                # Mask area in pixels
    centroid: Optional[Tuple[int, int]] = None  # Mask centroid (x, y)

    def __post_init__(self):
        """Calculate derived properties."""
        if self.mask is not None:
            self.area_pixels = int(np.sum(self.mask > 0))
            if self.area_pixels > 0:
                # Calculate centroid
                coords = np.where(self.mask > 0)
                self.centroid = (int(np.mean(coords[1])), int(np.mean(coords[0])))
                # Calculate bounding box if not provided
                if self.bbox is None:
                    y_min, y_max = coords[0].min(), coords[0].max()
                    x_min, x_max = coords[1].min(), coords[1].max()
                    self.bbox = (int(x_min), int(y_min), int(x_max), int(y_max))


@dataclass
class SegmentationResult:
    """Complete segmentation result for an image."""
    masks: List[SegmentationMask]
    semantic_map: Optional[np.ndarray] = None  # (H, W) class labels
    instance_map: Optional[np.ndarray] = None  # (H, W) instance IDs
    confidence_map: Optional[np.ndarray] = None  # (H, W) confidence values
    num_classes: int = 0
    num_instances: int = 0
    image_shape: Tuple[int, int] = (0, 0)  # (H, W)
    processing_time_ms: float = 0.0

    def get_class_mask(self, class_id: int) -> Optional[np.ndarray]:
        """Get combined mask for all instances of a class."""
        combined = None
        for mask in self.masks:
            if mask.class_id == class_id:
                if combined is None:
                    combined = mask.mask.copy()
                else:
                    combined = np.logical_or(combined, mask.mask)
        return combined.astype(np.uint8) * 255 if combined is not None else None

    def get_instance_mask(self, instance_id: int) -> Optional[np.ndarray]:
        """Get mask for a specific instance."""
        for mask in self.masks:
            if mask.instance_id == instance_id:
                return mask.mask
        return None

    def to_color_map(self, palette: Optional[Dict[int, Tuple[int, int, int]]] = None) -> np.ndarray:
        """Convert semantic map to color visualization."""
        if self.semantic_map is None:
            return np.zeros((*self.image_shape, 3), dtype=np.uint8)

        # Default palette (for geospatial/land cover classes)
        if palette is None:
            palette = DEFAULT_GEOSPATIAL_PALETTE

        color_map = np.zeros((*self.semantic_map.shape, 3), dtype=np.uint8)
        for class_id, color in palette.items():
            color_map[self.semantic_map == class_id] = color

        return color_map


# Default color palettes
DEFAULT_GEOSPATIAL_PALETTE = {
    0: (0, 0, 0),        # Background / No data
    1: (34, 139, 34),    # Vegetation / Forest
    2: (30, 144, 255),   # Water
    3: (210, 180, 140),  # Bare soil / Rock
    4: (128, 128, 128),  # Urban / Built-up
    5: (255, 255, 255),  # Snow / Ice
    6: (255, 215, 0),    # Agriculture / Cropland
    7: (139, 69, 19),    # Wetland
    8: (255, 165, 0),    # Sand / Desert
    9: (50, 205, 50),    # Grassland
}

DEFAULT_DRIVING_PALETTE = {
    0: (0, 0, 0),        # Background
    1: (128, 64, 128),   # Road
    2: (244, 35, 232),   # Sidewalk
    3: (70, 70, 70),     # Building
    4: (102, 102, 156),  # Wall
    5: (190, 153, 153),  # Fence
    6: (153, 153, 153),  # Pole
    7: (250, 170, 30),   # Traffic light
    8: (220, 220, 0),    # Traffic sign
    9: (107, 142, 35),   # Vegetation
    10: (152, 251, 152), # Terrain
    11: (70, 130, 180),  # Sky
    12: (220, 20, 60),   # Person
    13: (255, 0, 0),     # Rider
    14: (0, 0, 142),     # Car
    15: (0, 0, 70),      # Truck
    16: (0, 60, 100),    # Bus
    17: (0, 80, 100),    # Train
    18: (0, 0, 230),     # Motorcycle
    19: (119, 11, 32),   # Bicycle
}

# Land cover classes for remote sensing
LAND_COVER_CLASSES = {
    0: "background",
    1: "vegetation",
    2: "water",
    3: "bare_soil",
    4: "urban",
    5: "snow_ice",
    6: "agriculture",
    7: "wetland",
    8: "sand",
    9: "grassland",
}


class YOLOSegmenter:
    """
    YOLO-based instance segmentation.

    Uses YOLOv8-seg or YOLOv11-seg models for real-time
    instance segmentation with object detection.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "auto",
    ):
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.model = None
        self.class_names = []

        self._load_model(model_path)

    def _load_model(self, model_path: Optional[str]):
        """Load YOLO segmentation model."""
        try:
            from ultralytics import YOLO

            if model_path is None:
                # Try YOLOv11-seg first, fall back to YOLOv8-seg
                for model_name in ["yolo11n-seg.pt", "yolov8n-seg.pt"]:
                    try:
                        self.model = YOLO(model_name)
                        logger.info(f"Loaded segmentation model: {model_name}")
                        break
                    except Exception:
                        continue
            else:
                self.model = YOLO(model_path)

            if self.model is not None:
                self.class_names = self.model.names

        except ImportError:
            logger.warning("Ultralytics not installed. YOLO segmentation unavailable.")
        except Exception as e:
            logger.error(f"Failed to load YOLO segmentation model: {e}")

    def segment(self, image: np.ndarray) -> SegmentationResult:
        """
        Perform instance segmentation on an image.

        Args:
            image: BGR image (H, W, 3)

        Returns:
            SegmentationResult with instance masks
        """
        import time
        start_time = time.perf_counter()

        if self.model is None:
            return SegmentationResult(
                masks=[],
                image_shape=image.shape[:2],
            )

        # Run inference
        results = self.model(
            image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device if self.device != "auto" else None,
            verbose=False,
        )

        masks = []
        instance_id = 0

        for result in results:
            if result.masks is None:
                continue

            for i, (mask_data, box, conf, cls) in enumerate(zip(
                result.masks.data.cpu().numpy(),
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.boxes.cls.cpu().numpy(),
            )):
                # Resize mask to original image size
                mask_resized = cv2.resize(
                    mask_data.astype(np.uint8),
                    (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_NEAREST
                )

                class_id = int(cls)
                class_name = self.class_names.get(class_id, f"class_{class_id}")

                seg_mask = SegmentationMask(
                    mask=mask_resized,
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(conf),
                    instance_id=instance_id,
                    bbox=(int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                )
                masks.append(seg_mask)
                instance_id += 1

        # Build instance map
        instance_map = np.zeros(image.shape[:2], dtype=np.int32)
        for mask in masks:
            instance_map[mask.mask > 0] = mask.instance_id + 1

        processing_time = (time.perf_counter() - start_time) * 1000

        return SegmentationResult(
            masks=masks,
            instance_map=instance_map,
            num_classes=len(set(m.class_id for m in masks)),
            num_instances=len(masks),
            image_shape=image.shape[:2],
            processing_time_ms=processing_time,
        )


class SemanticSegmenter:
    """
    Semantic segmentation for land cover / terrain classification.

    Designed for geospatial and remote sensing applications.
    Supports custom class definitions and multi-band imagery.
    """

    def __init__(
        self,
        num_classes: int = 10,
        class_names: Optional[Dict[int, str]] = None,
        model_path: Optional[str] = None,
        device: str = "auto",
    ):
        self.num_classes = num_classes
        self.class_names = class_names or LAND_COVER_CLASSES
        self.device = device
        self.model = None

        if model_path:
            self._load_model(model_path)

    def _load_model(self, model_path: str):
        """Load a pre-trained semantic segmentation model."""
        try:
            import torch
            self.model = torch.load(model_path, map_location="cpu")
            logger.info(f"Loaded semantic segmentation model from {model_path}")
        except Exception as e:
            logger.warning(f"Could not load model: {e}")

    def segment(
        self,
        image: np.ndarray,
        use_morphology: bool = True,
    ) -> SegmentationResult:
        """
        Perform semantic segmentation.

        For demonstration, uses color-based segmentation when no model is loaded.
        In production, would use a trained deep learning model.

        Args:
            image: BGR image (H, W, 3) or multi-band (H, W, C)
            use_morphology: Apply morphological operations for cleaner masks

        Returns:
            SegmentationResult with semantic map
        """
        import time
        start_time = time.perf_counter()

        h, w = image.shape[:2]

        if self.model is not None:
            # Use trained model
            semantic_map = self._model_inference(image)
        else:
            # Fallback: simple color-based segmentation (demo mode)
            semantic_map = self._color_based_segmentation(image)

        if use_morphology:
            semantic_map = self._apply_morphology(semantic_map)

        # Generate masks for each class
        masks = []
        for class_id in np.unique(semantic_map):
            if class_id == 0:  # Skip background
                continue

            class_mask = (semantic_map == class_id).astype(np.uint8)
            class_name = self.class_names.get(class_id, f"class_{class_id}")

            # Calculate confidence based on mask consistency
            confidence = self._estimate_confidence(class_mask)

            seg_mask = SegmentationMask(
                mask=class_mask,
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
            )
            masks.append(seg_mask)

        processing_time = (time.perf_counter() - start_time) * 1000

        return SegmentationResult(
            masks=masks,
            semantic_map=semantic_map,
            num_classes=len(masks),
            num_instances=0,  # Semantic segmentation doesn't have instances
            image_shape=(h, w),
            processing_time_ms=processing_time,
        )

    def _color_based_segmentation(self, image: np.ndarray) -> np.ndarray:
        """Simple color-based segmentation for demo/testing."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        semantic_map = np.zeros(image.shape[:2], dtype=np.uint8)

        # Vegetation (green)
        green_mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
        semantic_map[green_mask > 0] = 1

        # Water (blue)
        blue_mask = cv2.inRange(hsv, (90, 50, 50), (130, 255, 255))
        semantic_map[blue_mask > 0] = 2

        # Bare soil / brown
        brown_mask = cv2.inRange(hsv, (10, 50, 50), (25, 255, 200))
        semantic_map[brown_mask > 0] = 3

        # Urban / gray
        gray_mask = cv2.inRange(hsv, (0, 0, 50), (180, 30, 200))
        semantic_map[gray_mask > 0] = 4

        return semantic_map

    def _model_inference(self, image: np.ndarray) -> np.ndarray:
        """Run model inference for semantic segmentation."""
        import torch

        # Preprocess
        img_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0)

        # Inference
        with torch.no_grad():
            output = self.model(img_tensor)

        # Get class predictions
        semantic_map = output.argmax(dim=1).squeeze().numpy().astype(np.uint8)

        return semantic_map

    def _apply_morphology(self, semantic_map: np.ndarray) -> np.ndarray:
        """Apply morphological operations to clean up segmentation."""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        cleaned = np.zeros_like(semantic_map)
        for class_id in np.unique(semantic_map):
            if class_id == 0:
                continue
            class_mask = (semantic_map == class_id).astype(np.uint8)
            # Opening to remove noise
            class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_OPEN, kernel)
            # Closing to fill holes
            class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_CLOSE, kernel)
            cleaned[class_mask > 0] = class_id

        return cleaned

    def _estimate_confidence(self, mask: np.ndarray) -> float:
        """Estimate confidence based on mask properties."""
        if mask.sum() == 0:
            return 0.0

        # Larger, more contiguous masks get higher confidence
        area_ratio = mask.sum() / mask.size

        # Find contours and measure compactness
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            return 0.5

        # Use largest contour
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        perimeter = cv2.arcLength(largest, True)

        if perimeter > 0:
            compactness = 4 * np.pi * area / (perimeter ** 2)
        else:
            compactness = 0.5

        # Combine metrics
        confidence = 0.5 + 0.25 * min(area_ratio * 10, 1.0) + 0.25 * compactness

        return min(confidence, 1.0)


class SegmentationVisualizer:
    """Visualization utilities for segmentation results."""

    @staticmethod
    def overlay_masks(
        image: np.ndarray,
        result: SegmentationResult,
        alpha: float = 0.5,
        palette: Optional[Dict[int, Tuple[int, int, int]]] = None,
        show_labels: bool = True,
    ) -> np.ndarray:
        """
        Overlay segmentation masks on image.

        Args:
            image: Original BGR image
            result: Segmentation result
            alpha: Transparency (0-1)
            palette: Color palette for classes
            show_labels: Whether to show class labels

        Returns:
            Image with overlaid masks
        """
        overlay = image.copy()

        if palette is None:
            palette = DEFAULT_GEOSPATIAL_PALETTE

        # Draw masks
        for mask in result.masks:
            color = palette.get(mask.class_id, (128, 128, 128))
            colored_mask = np.zeros_like(image)
            colored_mask[mask.mask > 0] = color
            overlay = cv2.addWeighted(
                overlay, 1.0,
                colored_mask, alpha,
                0
            )

        # Draw labels
        if show_labels:
            for mask in result.masks:
                if mask.centroid is not None:
                    label = f"{mask.class_name}"
                    if mask.confidence < 1.0:
                        label += f" {mask.confidence:.0%}"

                    cv2.putText(
                        overlay,
                        label,
                        mask.centroid,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        2,
                    )
                    cv2.putText(
                        overlay,
                        label,
                        mask.centroid,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        1,
                    )

        return overlay

    @staticmethod
    def create_mask_grid(
        result: SegmentationResult,
        image_shape: Tuple[int, int],
        cols: int = 3,
    ) -> np.ndarray:
        """Create a grid visualization of individual masks."""
        masks = result.masks
        if not masks:
            return np.zeros((*image_shape, 3), dtype=np.uint8)

        rows = (len(masks) + cols - 1) // cols
        cell_h, cell_w = image_shape[0] // rows, image_shape[1] // cols

        grid = np.zeros((cell_h * rows, cell_w * cols, 3), dtype=np.uint8)

        for i, mask in enumerate(masks):
            row, col = i // cols, i % cols
            y, x = row * cell_h, col * cell_w

            # Resize mask
            mask_resized = cv2.resize(
                mask.mask.astype(np.uint8) * 255,
                (cell_w, cell_h),
                interpolation=cv2.INTER_NEAREST
            )

            # Colorize
            color = DEFAULT_GEOSPATIAL_PALETTE.get(mask.class_id, (128, 128, 128))
            colored = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
            colored[mask_resized > 0] = color

            grid[y:y+cell_h, x:x+cell_w] = colored

            # Add label
            cv2.putText(
                grid,
                mask.class_name[:10],
                (x + 5, y + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )

        return grid
