"""
ONNX Runtime Inference Engine.

Provides optimized inference using ONNX Runtime with support for:
- CPU execution with OpenMP parallelization
- CUDA GPU acceleration
- TensorRT optimization (if available)
- Dynamic batching
- Memory-efficient preprocessing

This module enables deployment-ready inference without PyTorch dependency.
"""

import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # Will raise error when used


class ExecutionProvider(Enum):
    """Available ONNX Runtime execution providers."""
    CPU = "CPUExecutionProvider"
    CUDA = "CUDAExecutionProvider"
    TENSORRT = "TensorrtExecutionProvider"
    DIRECTML = "DmlExecutionProvider"  # Windows GPU
    COREML = "CoreMLExecutionProvider"  # macOS


@dataclass
class InferenceConfig:
    """Configuration for ONNX inference."""
    # Model settings
    model_path: str
    input_size: Tuple[int, int] = (640, 640)  # (width, height)

    # Execution settings
    providers: Optional[List[str]] = None  # Auto-detect if None
    num_threads: int = 4
    enable_memory_arena: bool = True

    # Preprocessing
    normalize: bool = True
    mean: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    std: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    swap_rb: bool = True  # BGR to RGB

    # Postprocessing
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45


@dataclass
class InferenceResult:
    """Container for inference results."""
    boxes: np.ndarray  # (N, 4) - x1, y1, x2, y2
    scores: np.ndarray  # (N,) - confidence scores
    class_ids: np.ndarray  # (N,) - class indices
    inference_time_ms: float
    preprocess_time_ms: float
    postprocess_time_ms: float

    @property
    def total_time_ms(self) -> float:
        return self.preprocess_time_ms + self.inference_time_ms + self.postprocess_time_ms

    @property
    def fps(self) -> float:
        return 1000 / self.total_time_ms if self.total_time_ms > 0 else 0

    @property
    def count(self) -> int:
        return len(self.boxes)


class ONNXInferenceEngine:
    """
    High-performance ONNX Runtime inference engine.

    Provides deployment-ready inference with automatic hardware acceleration.
    """

    def __init__(self, config: InferenceConfig):
        """
        Initialize inference engine.

        Args:
            config: Inference configuration
        """
        if ort is None:
            raise ImportError(
                "onnxruntime not installed. "
                "Run: pip install onnxruntime or onnxruntime-gpu"
            )

        self.config = config
        self._validate_model()

        # Create session
        self.session = self._create_session()

        # Get model metadata
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Determine input dtype
        input_type = self.session.get_inputs()[0].type
        self.input_dtype = np.float16 if "float16" in input_type else np.float32

        # Warmup
        self._warmup()

        print(f"[ONNXEngine] Initialized with providers: {self.session.get_providers()}")
        print(f"[ONNXEngine] Input: {self.input_name} {self.input_shape} ({self.input_dtype})")

    def _validate_model(self):
        """Validate model file exists."""
        path = Path(self.config.model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")
        if path.suffix.lower() != ".onnx":
            raise ValueError(f"Expected .onnx file, got: {path.suffix}")

    def _create_session(self) -> "ort.InferenceSession":
        """Create optimized ONNX Runtime session."""
        # Session options
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if self.config.num_threads > 0:
            sess_options.intra_op_num_threads = self.config.num_threads
            sess_options.inter_op_num_threads = self.config.num_threads

        if self.config.enable_memory_arena:
            sess_options.enable_cpu_mem_arena = True
            sess_options.enable_mem_pattern = True
            sess_options.enable_mem_reuse = True

        # Determine providers
        providers = self.config.providers
        if providers is None:
            providers = self._detect_providers()

        return ort.InferenceSession(
            self.config.model_path,
            sess_options,
            providers=providers,
        )

    def _detect_providers(self) -> List[str]:
        """Auto-detect available execution providers."""
        available = ort.get_available_providers()
        selected = []

        # Priority order
        priority = [
            ExecutionProvider.TENSORRT.value,
            ExecutionProvider.CUDA.value,
            ExecutionProvider.DIRECTML.value,
            ExecutionProvider.COREML.value,
            ExecutionProvider.CPU.value,
        ]

        for provider in priority:
            if provider in available:
                selected.append(provider)
                # For GPU providers, also add CPU as fallback
                if provider != ExecutionProvider.CPU.value:
                    selected.append(ExecutionProvider.CPU.value)
                break

        return selected if selected else [ExecutionProvider.CPU.value]

    def _warmup(self, iterations: int = 3):
        """Warmup model with dummy inference."""
        h, w = self.config.input_size[1], self.config.input_size[0]
        dummy = np.zeros((1, 3, h, w), dtype=self.input_dtype)

        for _ in range(iterations):
            self.session.run(self.output_names, {self.input_name: dummy})

    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """
        Preprocess image for inference.

        Args:
            image: Input image (BGR, HWC)

        Returns:
            Tuple of (preprocessed tensor, scale_x, scale_y)
        """
        t_start = time.perf_counter()

        orig_h, orig_w = image.shape[:2]
        target_w, target_h = self.config.input_size

        # Compute scale
        scale_x = target_w / orig_w
        scale_y = target_h / orig_h

        # Resize
        resized = cv2.resize(image, (target_w, target_h))

        # BGR to RGB
        if self.config.swap_rb:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # HWC to CHW
        transposed = resized.transpose(2, 0, 1)

        # Normalize
        if self.config.normalize:
            tensor = transposed.astype(np.float32) / 255.0
            # Apply mean/std if specified
            if self.config.mean != (0.0, 0.0, 0.0):
                mean = np.array(self.config.mean).reshape(3, 1, 1)
                tensor = tensor - mean
            if self.config.std != (1.0, 1.0, 1.0):
                std = np.array(self.config.std).reshape(3, 1, 1)
                tensor = tensor / std
        else:
            tensor = transposed.astype(np.float32)

        # Add batch dimension
        tensor = np.expand_dims(tensor, axis=0)

        # Convert to target dtype
        tensor = tensor.astype(self.input_dtype)

        preprocess_time = (time.perf_counter() - t_start) * 1000

        return tensor, scale_x, scale_y, preprocess_time

    def infer(self, image: np.ndarray) -> InferenceResult:
        """
        Run inference on a single image.

        Args:
            image: Input image (BGR, HWC)

        Returns:
            InferenceResult with detections
        """
        orig_h, orig_w = image.shape[:2]

        # Preprocess
        tensor, scale_x, scale_y, preprocess_time = self.preprocess(image)

        # Inference
        t_infer_start = time.perf_counter()
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        inference_time = (time.perf_counter() - t_infer_start) * 1000

        # Postprocess
        t_post_start = time.perf_counter()
        boxes, scores, class_ids = self.postprocess(
            outputs, scale_x, scale_y, orig_w, orig_h
        )
        postprocess_time = (time.perf_counter() - t_post_start) * 1000

        return InferenceResult(
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            inference_time_ms=inference_time,
            preprocess_time_ms=preprocess_time,
            postprocess_time_ms=postprocess_time,
        )

    def postprocess(
        self,
        outputs: List[np.ndarray],
        scale_x: float,
        scale_y: float,
        orig_w: int,
        orig_h: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Postprocess model outputs.

        Handles YOLO output format: (batch, num_detections, 4+num_classes)
        or (batch, 4+num_classes, num_detections)
        """
        output = outputs[0]

        # Handle different output shapes
        if len(output.shape) == 3:
            # (batch, features, detections) -> (batch, detections, features)
            if output.shape[1] < output.shape[2]:
                output = output.transpose(0, 2, 1)

            output = output[0]  # Remove batch dim

        # Now output is (num_detections, features)
        # features = [x, y, w, h, class_scores...]
        # or features = [x1, y1, x2, y2, conf, class_id] for some models

        if output.shape[1] > 6:  # Has class scores
            # YOLO format: x, y, w, h, class_scores...
            boxes_xywh = output[:, :4]
            class_scores = output[:, 4:]

            # Get best class per detection
            class_ids = np.argmax(class_scores, axis=1)
            confidences = np.max(class_scores, axis=1)

            # Filter by confidence
            mask = confidences >= self.config.conf_threshold
            boxes_xywh = boxes_xywh[mask]
            confidences = confidences[mask]
            class_ids = class_ids[mask]

            # Convert xywh to xyxy
            boxes = np.zeros_like(boxes_xywh)
            boxes[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2  # x1
            boxes[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2  # y1
            boxes[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2  # x2
            boxes[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2  # y2

        else:
            # Already in x1, y1, x2, y2, conf, class_id format
            confidences = output[:, 4]
            class_ids = output[:, 5].astype(int)
            boxes = output[:, :4]

            # Filter by confidence
            mask = confidences >= self.config.conf_threshold
            boxes = boxes[mask]
            confidences = confidences[mask]
            class_ids = class_ids[mask]

        # Scale boxes to original image size
        boxes[:, [0, 2]] /= scale_x
        boxes[:, [1, 3]] /= scale_y

        # Clip to image bounds
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h)

        # NMS
        if len(boxes) > 0:
            indices = self._nms(boxes, confidences, self.config.iou_threshold)
            boxes = boxes[indices]
            confidences = confidences[indices]
            class_ids = class_ids[indices]

        return boxes, confidences, class_ids

    def _nms(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        iou_threshold: float,
    ) -> np.ndarray:
        """Non-Maximum Suppression."""
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]

        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)

            if len(order) == 1:
                break

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h

            iou = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]

        return np.array(keep)

    def benchmark(
        self,
        image: np.ndarray,
        iterations: int = 100,
        warmup: int = 10,
    ) -> dict:
        """
        Run benchmark on inference engine.

        Args:
            image: Test image
            iterations: Number of benchmark iterations
            warmup: Warmup iterations

        Returns:
            Benchmark results dictionary
        """
        # Warmup
        for _ in range(warmup):
            self.infer(image)

        # Benchmark
        inference_times = []
        preprocess_times = []
        postprocess_times = []
        total_times = []

        for _ in range(iterations):
            result = self.infer(image)
            inference_times.append(result.inference_time_ms)
            preprocess_times.append(result.preprocess_time_ms)
            postprocess_times.append(result.postprocess_time_ms)
            total_times.append(result.total_time_ms)

        return {
            "iterations": iterations,
            "providers": self.session.get_providers(),
            "input_dtype": str(self.input_dtype),
            "inference_ms": {
                "mean": np.mean(inference_times),
                "std": np.std(inference_times),
                "min": np.min(inference_times),
                "max": np.max(inference_times),
                "p95": np.percentile(inference_times, 95),
            },
            "preprocess_ms": {
                "mean": np.mean(preprocess_times),
            },
            "postprocess_ms": {
                "mean": np.mean(postprocess_times),
            },
            "total_ms": {
                "mean": np.mean(total_times),
                "std": np.std(total_times),
            },
            "fps": {
                "mean": 1000 / np.mean(total_times),
                "max": 1000 / np.min(total_times),
            },
        }

    def get_info(self) -> dict:
        """Get engine information."""
        return {
            "model_path": self.config.model_path,
            "input_name": self.input_name,
            "input_shape": self.input_shape,
            "input_dtype": str(self.input_dtype),
            "output_names": self.output_names,
            "providers": self.session.get_providers(),
            "available_providers": ort.get_available_providers(),
        }


def create_engine(
    model_path: str,
    input_size: Tuple[int, int] = (640, 640),
    device: str = "auto",
    **kwargs,
) -> ONNXInferenceEngine:
    """
    Factory function to create inference engine.

    Args:
        model_path: Path to ONNX model
        input_size: Input resolution (width, height)
        device: "auto", "cpu", "cuda", "tensorrt"
        **kwargs: Additional config options

    Returns:
        Configured ONNXInferenceEngine
    """
    # Map device to providers
    provider_map = {
        "cpu": [ExecutionProvider.CPU.value],
        "cuda": [ExecutionProvider.CUDA.value, ExecutionProvider.CPU.value],
        "tensorrt": [
            ExecutionProvider.TENSORRT.value,
            ExecutionProvider.CUDA.value,
            ExecutionProvider.CPU.value,
        ],
        "auto": None,  # Auto-detect
    }

    providers = provider_map.get(device.lower())

    config = InferenceConfig(
        model_path=model_path,
        input_size=input_size,
        providers=providers,
        **kwargs,
    )

    return ONNXInferenceEngine(config)
