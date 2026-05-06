"""
Mask Generation Module for VeloGuard
======================================

Comprehensive mask generation and manipulation utilities:
- Binary mask generation from various inputs
- Multi-class mask encoding (one-hot, categorical)
- Mask refinement and post-processing
- COCO/Pascal VOC format export
- Georeferenced mask generation for remote sensing

Designed for creating training data for segmentation models.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Union, Any
from pathlib import Path
import numpy as np
import cv2
import json
import logging

logger = logging.getLogger(__name__)


@dataclass
class MaskConfig:
    """Configuration for mask generation."""
    output_size: Optional[Tuple[int, int]] = None  # (H, W), None = match input
    num_classes: int = 2  # Including background
    ignore_index: int = 255  # Index for ignored pixels
    min_area: int = 100  # Minimum object area in pixels
    fill_holes: bool = True
    remove_small_objects: bool = True
    smooth_edges: bool = False
    smooth_kernel_size: int = 5


@dataclass
class AnnotationMask:
    """A generated annotation mask with metadata."""
    mask: np.ndarray                          # (H, W) categorical or (H, W, C) one-hot
    num_classes: int
    class_ids: List[int] = field(default_factory=list)
    class_names: Dict[int, str] = field(default_factory=dict)
    instance_count: int = 0
    format: str = "categorical"               # "categorical", "one_hot", "binary"
    original_size: Optional[Tuple[int, int]] = None

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.mask.shape

    def to_categorical(self) -> np.ndarray:
        """Convert to categorical format (H, W) with class indices."""
        if self.format == "categorical":
            return self.mask
        elif self.format == "one_hot":
            return np.argmax(self.mask, axis=-1).astype(np.uint8)
        elif self.format == "binary":
            return self.mask.astype(np.uint8)
        return self.mask

    def to_one_hot(self) -> np.ndarray:
        """Convert to one-hot format (H, W, C)."""
        if self.format == "one_hot":
            return self.mask

        categorical = self.to_categorical()
        one_hot = np.zeros((*categorical.shape, self.num_classes), dtype=np.uint8)
        for c in range(self.num_classes):
            one_hot[:, :, c] = (categorical == c).astype(np.uint8)
        return one_hot

    def to_binary(self, class_id: int = 1) -> np.ndarray:
        """Convert to binary mask for specific class."""
        categorical = self.to_categorical()
        return (categorical == class_id).astype(np.uint8) * 255

    def get_class_mask(self, class_id: int) -> np.ndarray:
        """Get binary mask for specific class."""
        return self.to_binary(class_id)


class MaskGenerator:
    """
    Generate segmentation masks from various input sources.

    Supports:
    - Polygon annotations (COCO format)
    - Bounding boxes
    - Point prompts
    - Edge-based mask generation
    - Threshold-based mask generation
    """

    def __init__(self, config: Optional[MaskConfig] = None):
        """
        Initialize mask generator.

        Args:
            config: Mask generation configuration
        """
        self.config = config or MaskConfig()

    def from_polygons(
        self,
        polygons: List[List[Tuple[float, float]]],
        class_ids: List[int],
        image_size: Tuple[int, int],
        class_names: Optional[Dict[int, str]] = None,
    ) -> AnnotationMask:
        """
        Generate mask from polygon annotations.

        Args:
            polygons: List of polygons, each polygon is list of (x, y) points
            class_ids: Class ID for each polygon
            image_size: (height, width) of output mask
            class_names: Optional class name mapping

        Returns:
            AnnotationMask
        """
        h, w = image_size
        mask = np.zeros((h, w), dtype=np.uint8)

        for polygon, class_id in zip(polygons, class_ids):
            if len(polygon) < 3:
                continue

            # Convert to numpy array of points
            pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))

            # Fill polygon
            cv2.fillPoly(mask, [pts], int(class_id))

        # Post-process
        mask = self._postprocess_mask(mask)

        return AnnotationMask(
            mask=mask,
            num_classes=self.config.num_classes,
            class_ids=list(set(class_ids)),
            class_names=class_names or {},
            instance_count=len(polygons),
            format="categorical",
            original_size=image_size,
        )

    def from_bboxes(
        self,
        bboxes: List[Tuple[int, int, int, int]],
        class_ids: List[int],
        image_size: Tuple[int, int],
        as_filled: bool = True,
    ) -> AnnotationMask:
        """
        Generate mask from bounding boxes.

        Args:
            bboxes: List of (x1, y1, x2, y2) boxes
            class_ids: Class ID for each box
            image_size: (height, width) of output mask
            as_filled: Fill boxes (True) or just outlines (False)

        Returns:
            AnnotationMask
        """
        h, w = image_size
        mask = np.zeros((h, w), dtype=np.uint8)

        for bbox, class_id in zip(bboxes, class_ids):
            x1, y1, x2, y2 = map(int, bbox)

            if as_filled:
                mask[y1:y2, x1:x2] = class_id
            else:
                cv2.rectangle(mask, (x1, y1), (x2, y2), int(class_id), 2)

        return AnnotationMask(
            mask=mask,
            num_classes=self.config.num_classes,
            class_ids=list(set(class_ids)),
            instance_count=len(bboxes),
            format="categorical",
            original_size=image_size,
        )

    def from_points(
        self,
        points: List[Tuple[int, int]],
        class_ids: List[int],
        image_size: Tuple[int, int],
        radius: int = 5,
    ) -> AnnotationMask:
        """
        Generate mask from point annotations.

        Args:
            points: List of (x, y) points
            class_ids: Class ID for each point
            image_size: (height, width)
            radius: Radius around each point

        Returns:
            AnnotationMask
        """
        h, w = image_size
        mask = np.zeros((h, w), dtype=np.uint8)

        for point, class_id in zip(points, class_ids):
            x, y = map(int, point)
            cv2.circle(mask, (x, y), radius, int(class_id), -1)

        return AnnotationMask(
            mask=mask,
            num_classes=self.config.num_classes,
            class_ids=list(set(class_ids)),
            instance_count=len(points),
            format="categorical",
            original_size=image_size,
        )

    def from_threshold(
        self,
        image: np.ndarray,
        thresholds: List[Tuple[int, int, int]],
        method: str = "otsu",
    ) -> AnnotationMask:
        """
        Generate mask using thresholding methods.

        Args:
            image: Input image
            thresholds: List of (low, high, class_id) for range thresholding
            method: "otsu", "adaptive", or "range"

        Returns:
            AnnotationMask
        """
        h, w = image.shape[:2]

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        if method == "otsu":
            _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        elif method == "adaptive":
            mask = cv2.adaptiveThreshold(
                gray, 1,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11, 2
            )

        elif method == "range":
            mask = np.zeros((h, w), dtype=np.uint8)
            for low, high, class_id in thresholds:
                range_mask = cv2.inRange(gray, low, high)
                mask[range_mask > 0] = class_id

        else:
            mask = np.zeros((h, w), dtype=np.uint8)

        mask = self._postprocess_mask(mask)

        return AnnotationMask(
            mask=mask,
            num_classes=self.config.num_classes,
            format="categorical",
            original_size=(h, w),
        )

    def from_edges(
        self,
        image: np.ndarray,
        low_threshold: int = 50,
        high_threshold: int = 150,
        dilate: int = 2,
    ) -> AnnotationMask:
        """
        Generate mask from edge detection.

        Args:
            image: Input image
            low_threshold: Canny low threshold
            high_threshold: Canny high threshold
            dilate: Dilation iterations

        Returns:
            AnnotationMask with edge regions
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Edge detection
        edges = cv2.Canny(gray, low_threshold, high_threshold)

        # Dilate edges
        if dilate > 0:
            kernel = np.ones((3, 3), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=dilate)

        # Fill enclosed regions
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, contours, -1, 1, -1)

        return AnnotationMask(
            mask=mask,
            num_classes=2,
            format="categorical",
            original_size=image.shape[:2],
        )

    def from_color_ranges(
        self,
        image: np.ndarray,
        color_ranges: Dict[int, Tuple[Tuple[int, int, int], Tuple[int, int, int]]],
    ) -> AnnotationMask:
        """
        Generate mask based on HSV color ranges.

        Useful for satellite imagery with distinct color signatures.

        Args:
            image: BGR input image
            color_ranges: {class_id: ((h_low, s_low, v_low), (h_high, s_high, v_high))}

        Returns:
            AnnotationMask
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        for class_id, (lower, upper) in color_ranges.items():
            lower_np = np.array(lower, dtype=np.uint8)
            upper_np = np.array(upper, dtype=np.uint8)
            class_mask = cv2.inRange(hsv, lower_np, upper_np)
            mask[class_mask > 0] = class_id

        mask = self._postprocess_mask(mask)

        return AnnotationMask(
            mask=mask,
            num_classes=max(color_ranges.keys()) + 1,
            class_ids=list(color_ranges.keys()),
            format="categorical",
            original_size=(h, w),
        )

    def _postprocess_mask(self, mask: np.ndarray) -> np.ndarray:
        """Apply post-processing to clean up mask."""
        # Remove small objects
        if self.config.remove_small_objects:
            mask = self._remove_small_objects(mask)

        # Fill holes
        if self.config.fill_holes:
            mask = self._fill_holes(mask)

        # Smooth edges
        if self.config.smooth_edges:
            mask = self._smooth_edges(mask)

        return mask

    def _remove_small_objects(self, mask: np.ndarray) -> np.ndarray:
        """Remove objects smaller than min_area."""
        for class_id in np.unique(mask):
            if class_id == 0:  # Skip background
                continue

            class_mask = (mask == class_id).astype(np.uint8)
            contours, _ = cv2.findContours(class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                if cv2.contourArea(contour) < self.config.min_area:
                    cv2.drawContours(mask, [contour], -1, 0, -1)

        return mask

    def _fill_holes(self, mask: np.ndarray) -> np.ndarray:
        """Fill holes in mask regions."""
        filled = np.zeros_like(mask)

        for class_id in np.unique(mask):
            if class_id == 0:
                continue

            class_mask = (mask == class_id).astype(np.uint8)

            # Find contours and fill
            contours, _ = cv2.findContours(class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(filled, contours, -1, int(class_id), -1)

        return filled

    def _smooth_edges(self, mask: np.ndarray) -> np.ndarray:
        """Smooth mask edges using morphological operations."""
        kernel_size = self.config.smooth_kernel_size
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

        smoothed = np.zeros_like(mask)

        for class_id in np.unique(mask):
            if class_id == 0:
                continue

            class_mask = (mask == class_id).astype(np.uint8)
            class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_CLOSE, kernel)
            class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_OPEN, kernel)
            smoothed[class_mask > 0] = class_id

        return smoothed


class MaskExporter:
    """
    Export masks in various formats.

    Supports COCO, Pascal VOC, GeoTIFF, and custom formats.
    """

    def __init__(self, output_dir: Union[str, Path]):
        """
        Initialize exporter.

        Args:
            output_dir: Directory for exported files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def to_png(
        self,
        mask: AnnotationMask,
        filename: str,
        colorize: bool = False,
        palette: Optional[Dict[int, Tuple[int, int, int]]] = None,
    ) -> Path:
        """
        Export mask as PNG.

        Args:
            mask: AnnotationMask to export
            filename: Output filename
            colorize: Apply color palette
            palette: Color mapping {class_id: (B, G, R)}

        Returns:
            Path to saved file
        """
        output_path = self.output_dir / filename

        if colorize and palette:
            h, w = mask.mask.shape[:2]
            color_mask = np.zeros((h, w, 3), dtype=np.uint8)
            categorical = mask.to_categorical()

            for class_id, color in palette.items():
                color_mask[categorical == class_id] = color

            cv2.imwrite(str(output_path), color_mask)
        else:
            cv2.imwrite(str(output_path), mask.to_categorical())

        return output_path

    def to_coco_rle(
        self,
        mask: AnnotationMask,
        image_id: int,
        category_id: int,
    ) -> Dict:
        """
        Convert mask to COCO RLE format.

        Args:
            mask: Binary mask
            image_id: Image ID in dataset
            category_id: Category ID

        Returns:
            COCO annotation dict with RLE
        """
        binary_mask = mask.to_categorical()

        # Simple RLE encoding
        pixels = binary_mask.flatten()
        pixels = np.concatenate([[0], pixels, [0]])
        runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
        runs[1::2] -= runs[::2]

        return {
            "image_id": image_id,
            "category_id": category_id,
            "segmentation": {
                "counts": runs.tolist(),
                "size": list(binary_mask.shape),
            },
            "area": int(np.sum(binary_mask > 0)),
            "bbox": self._mask_to_bbox(binary_mask),
            "iscrowd": 0,
        }

    def to_coco_polygon(
        self,
        mask: AnnotationMask,
        image_id: int,
        category_id: int,
        simplify: bool = True,
        epsilon: float = 2.0,
    ) -> Dict:
        """
        Convert mask to COCO polygon format.

        Args:
            mask: Mask to convert
            image_id: Image ID
            category_id: Category ID
            simplify: Simplify polygon
            epsilon: Simplification tolerance

        Returns:
            COCO annotation dict with polygons
        """
        binary_mask = mask.to_binary(category_id)

        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        polygons = []
        for contour in contours:
            if simplify:
                contour = cv2.approxPolyDP(contour, epsilon, True)

            if len(contour) >= 3:
                polygon = contour.flatten().tolist()
                polygons.append(polygon)

        return {
            "image_id": image_id,
            "category_id": category_id,
            "segmentation": polygons,
            "area": int(np.sum(binary_mask > 0)),
            "bbox": self._mask_to_bbox(binary_mask),
            "iscrowd": 0,
        }

    def to_pascal_voc(
        self,
        mask: AnnotationMask,
        filename: str,
    ) -> Path:
        """
        Export mask in Pascal VOC format (indexed PNG).

        Args:
            mask: AnnotationMask to export
            filename: Output filename

        Returns:
            Path to saved file
        """
        output_path = self.output_dir / filename

        # Pascal VOC uses single-channel indexed PNG
        categorical = mask.to_categorical()
        cv2.imwrite(str(output_path), categorical)

        return output_path

    def to_geotiff(
        self,
        mask: AnnotationMask,
        filename: str,
        geo_metadata: Optional[Any] = None,
    ) -> Path:
        """
        Export mask as georeferenced GeoTIFF.

        Args:
            mask: AnnotationMask to export
            filename: Output filename
            geo_metadata: GeoMetadata from geospatial module

        Returns:
            Path to saved file
        """
        output_path = self.output_dir / filename

        try:
            import rasterio
            from rasterio.transform import Affine

            categorical = mask.to_categorical()

            # Build transform from metadata
            transform = None
            crs = None
            if geo_metadata is not None:
                if hasattr(geo_metadata, 'transform') and geo_metadata.transform:
                    gt = geo_metadata.transform
                    transform = Affine(gt[1], gt[2], gt[0], gt[4], gt[5], gt[3])
                if hasattr(geo_metadata, 'crs'):
                    crs = geo_metadata.crs

            with rasterio.open(
                output_path, 'w',
                driver='GTiff',
                height=categorical.shape[0],
                width=categorical.shape[1],
                count=1,
                dtype=categorical.dtype,
                crs=crs,
                transform=transform,
                compress='lzw',
            ) as dst:
                dst.write(categorical, 1)

        except ImportError:
            # Fallback to regular TIFF
            logger.warning("Rasterio not available, saving as regular TIFF")
            cv2.imwrite(str(output_path), mask.to_categorical())

        return output_path

    def _mask_to_bbox(self, mask: np.ndarray) -> List[int]:
        """Convert mask to bounding box [x, y, width, height]."""
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)

        if not rows.any():
            return [0, 0, 0, 0]

        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]

        return [int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)]


class MaskAnalyzer:
    """
    Analyze segmentation masks for quality metrics.

    Computes statistics useful for dataset analysis and validation.
    """

    @staticmethod
    def compute_statistics(mask: AnnotationMask) -> Dict[str, Any]:
        """
        Compute mask statistics.

        Args:
            mask: AnnotationMask to analyze

        Returns:
            Dict with statistics
        """
        categorical = mask.to_categorical()
        unique, counts = np.unique(categorical, return_counts=True)

        total_pixels = categorical.size
        stats = {
            "total_pixels": total_pixels,
            "num_classes": len(unique),
            "class_distribution": {},
            "class_percentages": {},
        }

        for class_id, count in zip(unique, counts):
            class_name = mask.class_names.get(int(class_id), f"class_{class_id}")
            stats["class_distribution"][class_name] = int(count)
            stats["class_percentages"][class_name] = count / total_pixels * 100

        return stats

    @staticmethod
    def compute_iou(
        pred_mask: np.ndarray,
        true_mask: np.ndarray,
        class_id: Optional[int] = None,
    ) -> float:
        """
        Compute Intersection over Union.

        Args:
            pred_mask: Predicted mask
            true_mask: Ground truth mask
            class_id: Specific class (None = all classes)

        Returns:
            IoU score (0-1)
        """
        if class_id is not None:
            pred = (pred_mask == class_id)
            true = (true_mask == class_id)
        else:
            pred = pred_mask > 0
            true = true_mask > 0

        intersection = np.logical_and(pred, true).sum()
        union = np.logical_or(pred, true).sum()

        if union == 0:
            return 1.0 if intersection == 0 else 0.0

        return intersection / union

    @staticmethod
    def compute_dice(
        pred_mask: np.ndarray,
        true_mask: np.ndarray,
        class_id: Optional[int] = None,
    ) -> float:
        """
        Compute Dice coefficient (F1 score for segmentation).

        Args:
            pred_mask: Predicted mask
            true_mask: Ground truth mask
            class_id: Specific class

        Returns:
            Dice score (0-1)
        """
        if class_id is not None:
            pred = (pred_mask == class_id)
            true = (true_mask == class_id)
        else:
            pred = pred_mask > 0
            true = true_mask > 0

        intersection = np.logical_and(pred, true).sum()
        total = pred.sum() + true.sum()

        if total == 0:
            return 1.0 if intersection == 0 else 0.0

        return 2 * intersection / total

    @staticmethod
    def boundary_iou(
        pred_mask: np.ndarray,
        true_mask: np.ndarray,
        dilation: int = 5,
    ) -> float:
        """
        Compute boundary IoU (focuses on edge quality).

        Args:
            pred_mask: Predicted mask
            true_mask: Ground truth mask
            dilation: Boundary width in pixels

        Returns:
            Boundary IoU score
        """
        kernel = np.ones((dilation, dilation), np.uint8)

        # Get boundaries
        pred_boundary = cv2.dilate(pred_mask.astype(np.uint8), kernel) - \
                       cv2.erode(pred_mask.astype(np.uint8), kernel)
        true_boundary = cv2.dilate(true_mask.astype(np.uint8), kernel) - \
                       cv2.erode(true_mask.astype(np.uint8), kernel)

        intersection = np.logical_and(pred_boundary > 0, true_boundary > 0).sum()
        union = np.logical_or(pred_boundary > 0, true_boundary > 0).sum()

        if union == 0:
            return 1.0

        return intersection / union
