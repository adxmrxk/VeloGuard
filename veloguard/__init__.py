"""
VeloGuard-Sim: Edge-Optimized Perception System
================================================

A production-ready computer vision pipeline featuring:

Core Modules:
- YOLOv11n/YOLOv8n object detection with edge optimization
- Multi-Object Tracking (MOT) with Kalman filtering
- Monocular depth estimation via pinhole camera model
- Time-to-Collision (TTC) and trajectory prediction
- Advanced threat assessment with risk scoring
- Bird's Eye View (BEV) projection
- ONNX Runtime inference engine for deployment

Usage:
    from veloguard import PerceptionPipeline, PipelineConfig

    # Quick start
    pipeline = PerceptionPipeline()
    result = pipeline.process_frame(frame)

    # With config file
    pipeline = PerceptionPipeline(config_path="config.yaml")

    # Access results
    print(f"Detected {len(result.tracks)} objects")
    print(f"Scene threat: {result.scene_summary['scene_threat_level']}")
"""

__version__ = "0.3.0"
__author__ = "VeloGuard Team"

# Core configuration
from .config import (
    CameraConfig,
    ObjectPriors,
    COCO_CLASSES,
    DRIVING_CLASSES,
    DEFAULT_DASHCAM_CONFIG,
    DEFAULT_SIMULATION_CONFIG,
)

# Detection
from .detector import (
    VeloGuardDetector,
    Detection,
    DetectionResult,
)

# Multi-Object Tracking
from .tracker import (
    MultiObjectTracker,
    TrackedObject,
    KalmanBoxTracker,
)

# Depth Estimation
from .depth_estimator import (
    PinholeDepthEstimator,
    DepthEstimate,
)

# Threat Assessment
from .threat_assessment import (
    ThreatAssessor,
    ThreatAssessment,
    ThreatLevel,
    TTCEstimate,
)

# Bird's Eye View
from .bev_projection import (
    BEVProjector,
    BEVConfig,
    BEVObject,
    create_side_by_side,
)

# ONNX Inference
from .inference_engine import (
    ONNXInferenceEngine,
    InferenceConfig,
    InferenceResult,
    create_engine,
    ExecutionProvider,
)

# Complete Pipeline
from .pipeline import (
    PerceptionPipeline,
    AsyncPipeline,
    PipelineConfig,
    FrameResult,
)

# Segmentation
from .segmentation import (
    YOLOSegmenter,
    SemanticSegmenter,
    SegmentationMask,
    SegmentationResult,
)

# Geospatial
from .geospatial import (
    RasterLoader,
    VectorLoader,
    GeoRaster,
    GeoMetadata,
    SpectralIndices,
    TileProcessor,
)

# Data Augmentation
from .augmentation import (
    AugmentationPipeline,
    AugmentationConfig,
    AugmentedSample,
    DatasetAugmentor,
)

# Mask Generation
from .mask_generator import (
    MaskGenerator,
    MaskExporter,
    MaskAnalyzer,
    AnnotationMask,
    MaskConfig,
)

# Evaluation Metrics
from .metrics import (
    DetectionEvaluator,
    TrackingEvaluator,
    SegmentationEvaluator,
    DepthEvaluator,
    DetectionMetrics,
    TrackingMetrics,
    SegmentationMetrics,
    DepthMetrics,
)

__all__ = [
    # Version
    "__version__",
    # Config
    "CameraConfig",
    "ObjectPriors",
    "COCO_CLASSES",
    "DRIVING_CLASSES",
    "DEFAULT_DASHCAM_CONFIG",
    "DEFAULT_SIMULATION_CONFIG",
    # Detection
    "VeloGuardDetector",
    "Detection",
    "DetectionResult",
    # Tracking
    "MultiObjectTracker",
    "TrackedObject",
    "KalmanBoxTracker",
    # Depth
    "PinholeDepthEstimator",
    "DepthEstimate",
    # Threat Assessment
    "ThreatAssessor",
    "ThreatAssessment",
    "ThreatLevel",
    "TTCEstimate",
    # BEV
    "BEVProjector",
    "BEVConfig",
    "BEVObject",
    "create_side_by_side",
    # ONNX
    "ONNXInferenceEngine",
    "InferenceConfig",
    "InferenceResult",
    "create_engine",
    "ExecutionProvider",
    # Pipeline
    "PerceptionPipeline",
    "AsyncPipeline",
    "PipelineConfig",
    "FrameResult",
    # Segmentation
    "YOLOSegmenter",
    "SemanticSegmenter",
    "SegmentationMask",
    "SegmentationResult",
    # Geospatial
    "RasterLoader",
    "VectorLoader",
    "GeoRaster",
    "GeoMetadata",
    "SpectralIndices",
    "TileProcessor",
    # Augmentation
    "AugmentationPipeline",
    "AugmentationConfig",
    "AugmentedSample",
    "DatasetAugmentor",
    # Mask Generation
    "MaskGenerator",
    "MaskExporter",
    "MaskAnalyzer",
    "AnnotationMask",
    "MaskConfig",
    # Evaluation Metrics
    "DetectionEvaluator",
    "TrackingEvaluator",
    "SegmentationEvaluator",
    "DepthEvaluator",
    "DetectionMetrics",
    "TrackingMetrics",
    "SegmentationMetrics",
    "DepthMetrics",
]
