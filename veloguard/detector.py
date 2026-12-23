"""
VeloGuard Detection Module.

Wraps Ultralytics YOLO for edge-optimized object detection.
Supports YOLOv11n (preferred) with YOLOv8n fallback.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Please install ultralytics: pip install ultralytics>=8.3.0")

from .config import COCO_CLASSES, DRIVING_CLASSES


@dataclass
class Detection:
    """Single object detection result."""

    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels
    bbox_center: Tuple[float, float]  # (cx, cy) in pixels
    bbox_width: int  # Width in pixels
    bbox_height: int  # Height in pixels

    @property
    def area(self) -> int:
        """Bounding box area in pixels."""
        return self.bbox_width * self.bbox_height

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox,
            "bbox_center": (round(self.bbox_center[0], 1), round(self.bbox_center[1], 1)),
            "bbox_width": self.bbox_width,
            "bbox_height": self.bbox_height,
        }


@dataclass
class DetectionResult:
    """Container for frame detection results with timing metadata."""

    detections: List[Detection]
    inference_time_ms: float
    preprocess_time_ms: float
    postprocess_time_ms: float
    total_time_ms: float
    frame_shape: Tuple[int, int, int]  # (H, W, C)

    @property
    def fps(self) -> float:
        """Effective frames per second."""
        return 1000.0 / self.total_time_ms if self.total_time_ms > 0 else 0.0

    @property
    def count(self) -> int:
        """Number of detections."""
        return len(self.detections)

    def filter_by_class(self, class_names: List[str]) -> List[Detection]:
        """Return detections matching specified class names."""
        return [d for d in self.detections if d.class_name in class_names]

    def filter_driving_relevant(self) -> List[Detection]:
        """Return only driving-relevant detections."""
        return [d for d in self.detections if d.class_name in DRIVING_CLASSES]


class VeloGuardDetector:
    """
    Edge-optimized YOLO detector for VeloGuard.

    Prioritizes inference speed with YOLOv11n (nano variant).
    Falls back to YOLOv8n if v11 unavailable.

    Attributes:
        model: Loaded YOLO model
        model_name: Name/path of loaded model
        device: Inference device ('cuda', 'cpu', 'mps')
        conf_threshold: Confidence threshold for detections
        iou_threshold: IoU threshold for NMS
    """

    # Model preference order: smallest/fastest first
    MODEL_PRIORITY = [
        "yolo11n.pt",  # YOLOv11 nano - smallest v11
        "yolov8n.pt",  # YOLOv8 nano - fallback
    ]

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        device: str = "auto",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        half_precision: bool = False,
        verbose: bool = False,
        input_size: Tuple[int, int] = (640, 640),
        filter_classes: Optional[List[str]] = None,
    ):
        """
        Initialize the VeloGuard detector.

        Args:
            model_path: Path to model weights. If None, auto-selects smallest available.
            device: Inference device ('auto', 'cuda', 'cpu', 'mps')
            conf_threshold: Confidence threshold [0-1]
            iou_threshold: IoU threshold for NMS [0-1]
            half_precision: Use FP16 inference (requires CUDA)
            verbose: Enable verbose model loading
            input_size: Inference resolution as (width, height)
            filter_classes: Restrict detection to these class names (None = all)
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.half_precision = half_precision
        self.verbose = verbose
        self.input_size = tuple(input_size)

        # Resolve class-name filter to the class IDs the model reports
        self.filter_classes = filter_classes
        self.filter_class_ids = self._resolve_class_filter(filter_classes)

        # Resolve device
        self.device = self._resolve_device(device)

        # Load model
        self.model, self.model_name = self._load_model(model_path)

        # Warmup model
        self._warmup()

    @staticmethod
    def _resolve_class_filter(
        filter_classes: Optional[List[str]],
    ) -> Optional[List[int]]:
        """Map class names to COCO class IDs, ignoring unknown names."""
        if not filter_classes:
            return None

        name_to_id = {name: idx for idx, name in enumerate(COCO_CLASSES)}
        ids = [name_to_id[n] for n in filter_classes if n in name_to_id]

        unknown = [n for n in filter_classes if n not in name_to_id]
        if unknown:
            print(f"[VeloGuard] Ignoring unknown filter_classes: {unknown}")

        return ids or None

    def _resolve_device(self, device: str) -> str:
        """Resolve 'auto' device to actual device."""
        if device != "auto":
            return device

        import torch

        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _load_model(self, model_path: Optional[Union[str, Path]]) -> Tuple[YOLO, str]:
        """Load YOLO model with fallback logic."""
        if model_path is not None:
            model = YOLO(str(model_path), verbose=self.verbose)
            return model, str(model_path)

        # Auto-select from priority list
        for model_name in self.MODEL_PRIORITY:
            try:
                model = YOLO(model_name, verbose=self.verbose)
                if not self.verbose:
                    print(f"[VeloGuard] Loaded {model_name} on {self.device}")
                return model, model_name
            except Exception as e:
                if self.verbose:
                    print(f"[VeloGuard] Could not load {model_name}: {e}")
                continue

        raise RuntimeError("No YOLO model could be loaded. Check ultralytics installation.")

    def _warmup(self, imgsz: Optional[int] = None):
        """Warmup model with dummy inference."""
        w, h = self.input_size
        dummy = np.zeros((h, w, 3), dtype=np.uint8) if imgsz is None else \
            np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        self.model.predict(
            dummy,
            device=self.device,
            imgsz=(h, w),
            half=self.half_precision,
            verbose=False,
        )

    def detect(
        self,
        image: np.ndarray,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        classes: Optional[List[int]] = None,
    ) -> DetectionResult:
        """
        Run object detection on a single image.

        Args:
            image: Input image as numpy array (BGR or RGB, HWC format)
            conf: Override confidence threshold
            iou: Override IoU threshold
            classes: Filter to specific class IDs

        Returns:
            DetectionResult containing detections and timing info
        """
        conf = conf if conf is not None else self.conf_threshold
        iou = iou if iou is not None else self.iou_threshold
        classes = classes if classes is not None else self.filter_class_ids

        # Time the full pipeline
        t_start = time.perf_counter()

        # Run inference
        results = self.model.predict(
            image,
            device=self.device,
            conf=conf,
            iou=iou,
            classes=classes,
            imgsz=(self.input_size[1], self.input_size[0]),  # ultralytics wants (h, w)
            half=self.half_precision,
            verbose=False,
        )

        t_end = time.perf_counter()

        # Parse results
        result = results[0]
        detections = self._parse_detections(result)

        # Extract timing from YOLO (if available)
        speed = getattr(result, "speed", {})
        preprocess_ms = speed.get("preprocess", 0.0)
        inference_ms = speed.get("inference", 0.0)
        postprocess_ms = speed.get("postprocess", 0.0)
        total_ms = (t_end - t_start) * 1000

        return DetectionResult(
            detections=detections,
            inference_time_ms=inference_ms,
            preprocess_time_ms=preprocess_ms,
            postprocess_time_ms=postprocess_ms,
            total_time_ms=total_ms,
            frame_shape=image.shape,
        )

    def _parse_detections(self, result) -> List[Detection]:
        """Parse YOLO result into Detection objects."""
        detections = []

        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes

        for i in range(len(boxes)):
            # Get box coordinates
            xyxy = boxes.xyxy[i].cpu().numpy()
            x1, y1, x2, y2 = map(int, xyxy)

            # Get class and confidence
            class_id = int(boxes.cls[i].cpu().numpy())
            confidence = float(boxes.conf[i].cpu().numpy())

            # Compute derived values
            width = x2 - x1
            height = y2 - y1
            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0

            # Get class name
            class_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"class_{class_id}"

            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                    bbox_center=(center_x, center_y),
                    bbox_width=width,
                    bbox_height=height,
                )
            )

        return detections

    def detect_batch(
        self,
        images: List[np.ndarray],
        conf: Optional[float] = None,
        iou: Optional[float] = None,
    ) -> List[DetectionResult]:
        """
        Run detection on a batch of images.

        Args:
            images: List of input images
            conf: Override confidence threshold
            iou: Override IoU threshold

        Returns:
            List of DetectionResult, one per image
        """
        return [self.detect(img, conf=conf, iou=iou) for img in images]

    def get_model_info(self) -> dict:
        """Get model metadata for benchmarking."""
        import torch

        # Get model parameters
        model_params = sum(p.numel() for p in self.model.model.parameters())
        model_size_mb = sum(
            p.numel() * p.element_size() for p in self.model.model.parameters()
        ) / (1024 * 1024)

        return {
            "model_name": self.model_name,
            "device": self.device,
            "half_precision": self.half_precision,
            "parameters": model_params,
            "size_mb": round(model_size_mb, 2),
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
        }

    def get_torch_model(self):
        """Get underlying PyTorch model for profiling."""
        return self.model.model
