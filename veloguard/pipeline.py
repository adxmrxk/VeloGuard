"""
Advanced Perception Pipeline.

Provides both synchronous and asynchronous processing pipelines
for real-time perception with:
- Multi-threaded frame processing
- Configurable via YAML
- Complete integration of all modules
- Performance monitoring
"""

import time
import threading
import queue
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import yaml

from .config import CameraConfig, ObjectPriors, COCO_CLASSES
from .detector import VeloGuardDetector, Detection, DetectionResult
from .depth_estimator import PinholeDepthEstimator, DepthEstimate
from .tracker import MultiObjectTracker, TrackedObject
from .threat_assessment import ThreatAssessor, ThreatAssessment
from .bev_projection import BEVProjector, BEVConfig, create_side_by_side
from .inference_engine import ONNXInferenceEngine, InferenceConfig


@dataclass
class FrameResult:
    """Complete result for a single frame."""
    frame_id: int
    timestamp: float

    # Raw results
    detections: List[Detection]
    tracks: List[TrackedObject]
    depth_estimates: Dict[int, DepthEstimate]  # track_id -> depth
    threat_assessments: List[ThreatAssessment]

    # Scene summary
    scene_summary: dict

    # Timing
    timing: dict

    # Visualizations (optional)
    annotated_frame: Optional[np.ndarray] = None
    bev_frame: Optional[np.ndarray] = None

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "detections_count": len(self.detections),
            "tracks_count": len(self.tracks),
            "threats": [t.to_dict() for t in self.threat_assessments],
            "scene_summary": self.scene_summary,
            "timing": self.timing,
        }


class ONNXDetectorAdapter:
    """
    Wraps ONNXInferenceEngine in the VeloGuardDetector interface.

    The pipeline only needs `.detect(frame) -> DetectionResult`, so this
    adapter lets the ONNX Runtime backend stand in for the PyTorch detector
    when `onnx_engine.enabled` is set in config.yaml.
    """

    def __init__(
        self,
        model_path: str,
        input_size: Tuple[int, int] = (640, 640),
        providers: Optional[List[str]] = None,
        num_threads: int = 4,
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        filter_classes: Optional[List[str]] = None,
    ):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"ONNX model not found: {model_path}\n"
                f"Export one first:  python export_onnx.py --fp32\n"
                f"(FP16 exports need a CUDA/TensorRT provider; FP32 runs anywhere)\n"
                f"Or set onnx_engine.enabled: false in config.yaml"
            )

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = tuple(input_size)
        self.model_name = str(model_path)

        try:
            self.engine = ONNXInferenceEngine(InferenceConfig(
                model_path=str(model_path),
                input_size=self.input_size,
                providers=providers,
                num_threads=num_threads,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            ))
        except Exception as e:
            # FP16 graphs only load under a GPU provider; on CPU the failure is
            # an opaque INVALID_GRAPH about a float16 Resize input.
            if "float16" in str(e) or "fp16" in str(model_path).lower():
                raise RuntimeError(
                    f"Could not load ONNX model: {model_path}\n"
                    f"FP16 ONNX models require a GPU execution provider "
                    f"(CUDA/TensorRT); the CPU provider cannot run them.\n"
                    f"Export an FP32 model instead:\n"
                    f"    python export_onnx.py --fp32\n"
                    f"then point onnx_engine.model_path at "
                    f"exports/yolo11n_fp32.onnx\n"
                    f"Original error: {e}"
                ) from e
            raise

        self.filter_classes = filter_classes
        self._allowed_ids = None
        if filter_classes:
            name_to_id = {n: i for i, n in enumerate(COCO_CLASSES)}
            self._allowed_ids = {
                name_to_id[n] for n in filter_classes if n in name_to_id
            }

    def detect(self, image: np.ndarray, **kwargs) -> DetectionResult:
        """Run ONNX inference and adapt the output to DetectionResult."""
        r = self.engine.infer(image)

        detections: List[Detection] = []
        for box, score, cid in zip(r.boxes, r.scores, r.class_ids):
            cid = int(cid)
            if self._allowed_ids is not None and cid not in self._allowed_ids:
                continue

            x1, y1, x2, y2 = (int(v) for v in box)
            w, h = x2 - x1, y2 - y1
            detections.append(Detection(
                class_id=cid,
                class_name=COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else str(cid),
                confidence=float(score),
                bbox=(x1, y1, x2, y2),
                bbox_center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                bbox_width=w,
                bbox_height=h,
            ))

        return DetectionResult(
            detections=detections,
            inference_time_ms=r.inference_time_ms,
            preprocess_time_ms=r.preprocess_time_ms,
            postprocess_time_ms=r.postprocess_time_ms,
            total_time_ms=(
                r.inference_time_ms + r.preprocess_time_ms + r.postprocess_time_ms
            ),
            frame_shape=image.shape,
        )


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""
    # Camera
    camera: CameraConfig = field(default_factory=CameraConfig)

    # Detector
    model_path: Optional[str] = None
    device: str = "auto"
    conf_threshold: float = 0.30
    iou_threshold: float = 0.45
    half_precision: bool = False
    input_size: Tuple[int, int] = (640, 640)
    filter_classes: Optional[List[str]] = None

    # ONNX Runtime detector backend (replaces the PyTorch detector when enabled)
    onnx_enabled: bool = False
    onnx_model_path: str = "exports/yolo11n_fp16.onnx"
    onnx_providers: Optional[List[str]] = None
    onnx_num_threads: int = 4

    # Tracker
    tracker_enabled: bool = True
    tracker_max_age: int = 30
    tracker_min_hits: int = 3
    tracker_iou_threshold: float = 0.3

    # Depth estimation
    depth_enabled: bool = True
    depth_min: float = 0.5
    depth_max: float = 200.0
    depth_prefer_width: bool = True
    depth_combine_estimates: bool = True
    depth_custom_priors: Optional[Dict[str, List[float]]] = None

    # Threat assessment
    threat_enabled: bool = True
    fps: float = 30.0
    ego_lane_width: float = 3.5
    prediction_horizon: int = 30
    ttc_thresholds: Optional[Dict[str, float]] = None
    dist_thresholds: Optional[Dict[str, float]] = None

    # BEV
    bev_enabled: bool = True
    bev_config: Optional[BEVConfig] = None

    # Visualization
    vis_enabled: bool = True
    show_bboxes: bool = True
    show_labels: bool = True
    show_distance: bool = True
    show_track_id: bool = True
    show_trajectory: bool = True
    show_risk: bool = True

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "PipelineConfig":
        """Load configuration from YAML file."""
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)

        config = cls()

        # Camera config
        if 'camera' in data:
            cam = data['camera']
            config.camera = CameraConfig(
                image_width=cam.get('image_width', 1920),
                image_height=cam.get('image_height', 1080),
                focal_length_mm=cam.get('focal_length_mm', 4.0),
                sensor_width_mm=cam.get('sensor_width_mm', 6.17),
                sensor_height_mm=cam.get('sensor_height_mm', 4.55),
            )

        # Detector config
        if 'detector' in data:
            det = data['detector']
            config.model_path = det.get('model_path')
            config.device = det.get('device', 'auto')
            config.conf_threshold = det.get('confidence_threshold', 0.30)
            config.iou_threshold = det.get('iou_threshold', 0.45)
            config.half_precision = det.get('half_precision', False)
            config.input_size = tuple(det.get('input_size', [640, 640]))
            config.filter_classes = det.get('filter_classes')

        # ONNX Runtime engine config
        if 'onnx_engine' in data:
            onx = data['onnx_engine'] or {}
            config.onnx_enabled = onx.get('enabled', False)
            config.onnx_model_path = onx.get(
                'model_path', 'exports/yolo11n_fp16.onnx'
            )
            config.onnx_providers = onx.get('providers')
            config.onnx_num_threads = onx.get('num_threads', 4)

        # Tracker config
        if 'tracker' in data:
            trk = data['tracker']
            config.tracker_enabled = trk.get('enabled', True)
            config.tracker_max_age = trk.get('max_age', 30)
            config.tracker_min_hits = trk.get('min_hits', 3)
            config.tracker_iou_threshold = trk.get('iou_threshold', 0.3)

        # Depth config
        if 'depth_estimation' in data:
            dep = data['depth_estimation']
            config.depth_enabled = dep.get('enabled', True)
            config.depth_min = dep.get('min_distance', 0.5)
            config.depth_max = dep.get('max_distance', 200.0)
            config.depth_prefer_width = dep.get('prefer_width', True)
            config.depth_combine_estimates = dep.get('combine_estimates', True)
            config.depth_custom_priors = dep.get('custom_priors') or None

        # Threat config
        if 'threat_assessment' in data:
            thr = data['threat_assessment']
            config.threat_enabled = thr.get('enabled', True)
            config.fps = thr.get('fps', 30.0)
            config.ego_lane_width = thr.get('ego_lane_width', 3.5)
            config.prediction_horizon = thr.get('prediction_horizon', 30)
            config.ttc_thresholds = {
                'critical': thr.get('ttc_critical', 1.5),
                'high': thr.get('ttc_high', 3.0),
                'medium': thr.get('ttc_medium', 5.0),
                'low': thr.get('ttc_low', 10.0),
            }
            config.dist_thresholds = {
                'critical': thr.get('dist_critical', 3.0),
                'high': thr.get('dist_high', 8.0),
                'medium': thr.get('dist_medium', 15.0),
                'low': thr.get('dist_low', 30.0),
            }

        # BEV config
        if 'bev' in data:
            bev = data['bev']
            config.bev_enabled = bev.get('enabled', True)
            config.bev_config = BEVConfig(
                width=bev.get('width', 400),
                height=bev.get('height', 600),
                x_range=tuple(bev.get('x_range', [-20.0, 20.0])),
                z_range=tuple(bev.get('z_range', [0.0, 60.0])),
                ego_width_m=bev.get('ego_width', 1.8),
                ego_length_m=bev.get('ego_length', 4.5),
                grid_spacing_m=bev.get('grid_spacing', 10.0),
                show_grid=bev.get('show_grid', True),
                show_ego=bev.get('show_ego', True),
                show_trajectories=bev.get('show_trajectories', True),
                show_danger_zones=bev.get('show_danger_zones', True),
            )

        # Visualization config
        if 'visualization' in data:
            vis = data['visualization']
            config.vis_enabled = vis.get('enabled', True)
            config.show_bboxes = vis.get('show_bboxes', True)
            config.show_labels = vis.get('show_labels', True)
            config.show_distance = vis.get('show_distance', True)
            config.show_track_id = vis.get('show_track_id', True)
            config.show_trajectory = vis.get('show_trajectory', True)
            config.show_risk = vis.get('show_risk', True)

        return config


class PerceptionPipeline:
    """
    Complete perception pipeline with all modules integrated.

    Processes frames through:
    1. Detection (YOLO)
    2. Tracking (Kalman MOT)
    3. Depth Estimation (Pinhole)
    4. Threat Assessment (TTC + Risk)
    5. Visualization (Camera + BEV)
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        config_path: Optional[str] = None,
    ):
        """
        Initialize perception pipeline.

        Args:
            config: Pipeline configuration object
            config_path: Path to YAML config file
        """
        if config_path:
            self.config = PipelineConfig.from_yaml(config_path)
        else:
            self.config = config or PipelineConfig()

        self._init_modules()
        self._frame_id = 0
        self._last_fps = 0.0

        print("[Pipeline] VeloGuard-Sim initialized")
        print(f"[Pipeline] Device: {self.config.device}")
        print(f"[Pipeline] Tracking: {self.config.tracker_enabled}")
        print(f"[Pipeline] Threat Assessment: {self.config.threat_enabled}")
        print(f"[Pipeline] BEV: {self.config.bev_enabled}")

    def _init_modules(self):
        """Initialize all pipeline modules."""
        # Detector: ONNX Runtime backend if requested, else PyTorch/Ultralytics
        if self.config.onnx_enabled:
            self.detector = ONNXDetectorAdapter(
                model_path=self.config.onnx_model_path,
                input_size=self.config.input_size,
                providers=self.config.onnx_providers,
                num_threads=self.config.onnx_num_threads,
                conf_threshold=self.config.conf_threshold,
                iou_threshold=self.config.iou_threshold,
                filter_classes=self.config.filter_classes,
            )
        else:
            self.detector = VeloGuardDetector(
                model_path=self.config.model_path,
                device=self.config.device,
                conf_threshold=self.config.conf_threshold,
                iou_threshold=self.config.iou_threshold,
                half_precision=self.config.half_precision,
                input_size=self.config.input_size,
                filter_classes=self.config.filter_classes,
            )

        # Tracker
        self.tracker = MultiObjectTracker(
            max_age=self.config.tracker_max_age,
            min_hits=self.config.tracker_min_hits,
            iou_threshold=self.config.tracker_iou_threshold,
        ) if self.config.tracker_enabled else None

        # Depth estimator
        priors = ObjectPriors()
        for name, dims in (self.config.depth_custom_priors or {}).items():
            if dims and len(dims) >= 2:
                priors.add_prior(name, float(dims[0]), float(dims[1]))

        self.depth_estimator = PinholeDepthEstimator(
            camera_config=self.config.camera,
            object_priors=priors,
            min_distance=self.config.depth_min,
            max_distance=self.config.depth_max,
            prefer_width=self.config.depth_prefer_width,
            combine_estimates=self.config.depth_combine_estimates,
        ) if self.config.depth_enabled else None

        # Threat assessor
        self.threat_assessor = ThreatAssessor(
            fps=self.config.fps,
            ego_lane_width=self.config.ego_lane_width,
            prediction_horizon=self.config.prediction_horizon,
            ttc_thresholds=self.config.ttc_thresholds,
            dist_thresholds=self.config.dist_thresholds,
        ) if self.config.threat_enabled else None

        # BEV projector
        self.bev_projector = BEVProjector(
            camera_config=self.config.camera,
            bev_config=self.config.bev_config,
        ) if self.config.bev_enabled else None

    def _reinit_camera_dependent_modules(self):
        """
        Rebuild only the modules that depend on camera intrinsics.

        Called when the input resolution changes mid-stream. The detector,
        tracker and threat assessor are deliberately left alone so that model
        weights are not reloaded and track IDs / depth history survive.
        """
        if self.depth_estimator is not None:
            # fx/fy are cached at construction, so refresh them too
            self.depth_estimator.camera = self.config.camera
            self.depth_estimator._fx = self.config.camera.fx
            self.depth_estimator._fy = self.config.camera.fy

        if self.bev_projector is not None:
            self.bev_projector = BEVProjector(
                camera_config=self.config.camera,
                bev_config=self.config.bev_config,
            )

    def process_frame(
        self,
        frame: np.ndarray,
        generate_viz: bool = True,
    ) -> FrameResult:
        """
        Process a single frame through the complete pipeline.

        Args:
            frame: Input frame (BGR)
            generate_viz: Generate visualization images

        Returns:
            FrameResult with all outputs
        """
        self._frame_id += 1
        timestamp = time.time()
        timing = {}

        # Reconfigure camera if image size changed.
        # Only the intrinsics-dependent modules are rebuilt: reinitialising
        # everything would reload the model from disk and reset the tracker,
        # throwing away track IDs and depth history on every resolution change.
        h, w = frame.shape[:2]
        if w != self.config.camera.image_width or h != self.config.camera.image_height:
            self.config.camera = CameraConfig(
                image_width=w,
                image_height=h,
                focal_length_mm=self.config.camera.focal_length_mm,
                sensor_width_mm=self.config.camera.sensor_width_mm,
                sensor_height_mm=self.config.camera.sensor_height_mm,
            )
            self._reinit_camera_dependent_modules()

        # 1. Detection
        t0 = time.perf_counter()
        detection_result = self.detector.detect(frame)
        timing['detection_ms'] = (time.perf_counter() - t0) * 1000

        # 2. Tracking
        t0 = time.perf_counter()
        if self.tracker:
            tracks = self.tracker.update(detection_result.detections)
        else:
            # Without tracker, create pseudo-tracks from detections
            tracks = self._detections_to_tracks(detection_result.detections)
        timing['tracking_ms'] = (time.perf_counter() - t0) * 1000

        # 3. Depth estimation (for tracked objects)
        t0 = time.perf_counter()
        depth_estimates: Dict[int, DepthEstimate] = {}
        if self.depth_estimator:
            for track in tracks:
                # Create detection-like object for depth estimation
                det = Detection(
                    class_id=track.class_id,
                    class_name=track.class_name,
                    confidence=track.confidence,
                    bbox=track.bbox,
                    bbox_center=track.center,
                    bbox_width=track.bbox[2] - track.bbox[0],
                    bbox_height=track.bbox[3] - track.bbox[1],
                )
                depth = self.depth_estimator.estimate_distance(det)
                depth_estimates[track.track_id] = depth
        timing['depth_ms'] = (time.perf_counter() - t0) * 1000

        # 4. Threat assessment
        t0 = time.perf_counter()
        threat_assessments: List[ThreatAssessment] = []
        scene_summary = {"scene_threat_level": "CLEAR", "total_objects": 0}
        if self.threat_assessor and depth_estimates:
            threat_assessments = self.threat_assessor.assess(
                tracks,
                depth_estimates,
                self.config.camera.image_width,
                self.config.camera.fx,
            )
            scene_summary = self.threat_assessor.get_scene_summary(threat_assessments)
        timing['threat_ms'] = (time.perf_counter() - t0) * 1000

        # 5. Visualization
        # The overlay is drawn before this frame's total is known, so show the
        # previous frame's rate (a rolling counter, as an FPS readout should be).
        # Frame 1 has no predecessor, so estimate from the stages measured so far.
        stages_ms = sum(timing.values())
        timing['fps'] = self._last_fps if self._last_fps > 0 else (
            1000 / stages_ms if stages_ms > 0 else 0.0
        )

        t0 = time.perf_counter()
        annotated_frame = None
        bev_frame = None

        if generate_viz and self.config.vis_enabled:
            annotated_frame = self._visualize_frame(
                frame, tracks, depth_estimates, threat_assessments, scene_summary, timing
            )

            if self.bev_projector:
                bev_frame = self.bev_projector.render(
                    tracks, depth_estimates, threat_assessments, self.config.fps
                )
        timing['visualization_ms'] = (time.perf_counter() - t0) * 1000

        # Finalise timing with the true measured values for this frame.
        timing.pop('fps', None)
        timing['total_ms'] = sum(timing.values())
        timing['fps'] = 1000 / timing['total_ms'] if timing['total_ms'] > 0 else 0.0
        self._last_fps = timing['fps']

        return FrameResult(
            frame_id=self._frame_id,
            timestamp=timestamp,
            detections=detection_result.detections,
            tracks=tracks,
            depth_estimates=depth_estimates,
            threat_assessments=threat_assessments,
            scene_summary=scene_summary,
            timing=timing,
            annotated_frame=annotated_frame,
            bev_frame=bev_frame,
        )

    def _detections_to_tracks(self, detections: List[Detection]) -> List[TrackedObject]:
        """Convert detections to pseudo-tracks (when tracker disabled)."""
        return [
            TrackedObject(
                track_id=i,
                class_name=d.class_name,
                class_id=d.class_id,
                confidence=d.confidence,
                bbox=d.bbox,
                center=d.bbox_center,
                velocity=(0.0, 0.0),
                velocity_magnitude=0.0,
                age=1,
                hits=1,
                trajectory=[d.bbox_center],
            )
            for i, d in enumerate(detections)
        ]

    def _visualize_frame(
        self,
        frame: np.ndarray,
        tracks: List[TrackedObject],
        depth_estimates: Dict[int, DepthEstimate],
        threats: List[ThreatAssessment],
        scene_summary: dict,
        timing: dict,
    ) -> np.ndarray:
        """Generate annotated frame visualization."""
        vis = frame.copy()

        # Threat lookup
        threat_lookup = {t.track_id: t for t in threats}

        # Color mapping
        threat_colors = {
            "CRITICAL": (0, 0, 255),
            "HIGH": (0, 100, 255),
            "MEDIUM": (0, 200, 255),
            "LOW": (0, 255, 100),
            "NONE": (0, 255, 0),
        }

        # Draw tracks
        for track in tracks:
            x1, y1, x2, y2 = track.bbox

            # Determine color
            threat = threat_lookup.get(track.track_id)
            if threat:
                color = threat_colors.get(threat.threat_level.name, (0, 255, 0))
            else:
                color = (255, 255, 0)

            # Bounding box
            if self.config.show_bboxes:
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            # Build label
            label_parts = []
            if self.config.show_track_id:
                label_parts.append(f"#{track.track_id}")
            if self.config.show_labels:
                label_parts.append(track.class_name)
            if self.config.show_distance and track.track_id in depth_estimates:
                dist = depth_estimates[track.track_id].distance_m
                label_parts.append(f"{dist:.1f}m")

            if label_parts:
                label = " ".join(label_parts)
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(
                    vis,
                    (x1, y1 - label_size[1] - 8),
                    (x1 + label_size[0] + 4, y1),
                    color,
                    -1,
                )
                cv2.putText(
                    vis,
                    label,
                    (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2,
                )

            # Trajectory
            if self.config.show_trajectory and len(track.trajectory) > 1:
                pts = np.array(track.trajectory, np.int32).reshape((-1, 1, 2))
                cv2.polylines(vis, [pts], False, color, 2)

        # Scene threat indicator
        if self.config.show_risk:
            threat_level = scene_summary.get("scene_threat_level", "CLEAR")
            threat_color = threat_colors.get(threat_level, (128, 128, 128))

            cv2.rectangle(vis, (10, 10), (180, 60), threat_color, -1)
            cv2.rectangle(vis, (10, 10), (180, 60), (255, 255, 255), 2)
            cv2.putText(
                vis,
                f"RISK: {threat_level}",
                (20, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        # FPS counter and object count, right-aligned against the frame edge.
        # Measuring each string keeps them inside the frame at any resolution;
        # fixed x-offsets clipped the longer ones.
        fps = timing.get('fps', 0)
        margin = 12
        for i, (text, scale, color) in enumerate((
            (f"FPS: {fps:.1f}", 0.7, (0, 255, 0)),
            (f"Objects: {len(tracks)}", 0.6, (255, 255, 255)),
        )):
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            cv2.putText(
                vis,
                text,
                (frame.shape[1] - tw - margin, margin + th + i * (th + 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                2,
            )

        return vis

    def get_combined_view(self, result: FrameResult) -> np.ndarray:
        """Get side-by-side camera + BEV view."""
        if result.annotated_frame is not None and result.bev_frame is not None:
            return create_side_by_side(result.annotated_frame, result.bev_frame)
        elif result.annotated_frame is not None:
            return result.annotated_frame
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def reset(self):
        """Reset pipeline state."""
        self._frame_id = 0
        if self.tracker:
            self.tracker.reset()


class AsyncPipeline:
    """
    Asynchronous perception pipeline for real-time processing.

    Uses multi-threading to process frames in parallel for
    maximum throughput on multi-core systems.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        config_path: Optional[str] = None,
        queue_size: int = 4,
        num_workers: int = 2,
    ):
        """
        Initialize async pipeline.

        Args:
            config: Pipeline configuration
            config_path: Path to YAML config
            queue_size: Input queue size
            num_workers: Number of processing workers
        """
        self.pipeline = PerceptionPipeline(config, config_path)
        self.queue_size = queue_size
        self.num_workers = num_workers

        # Queues
        self.input_queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self.output_queue: queue.Queue = queue.Queue(maxsize=queue_size)

        # Threading
        self._running = False
        self._workers: List[threading.Thread] = []
        self._lock = threading.Lock()

    def start(self):
        """Start async processing."""
        if self._running:
            return

        self._running = True

        for i in range(self.num_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"PipelineWorker-{i}",
                daemon=True,
            )
            worker.start()
            self._workers.append(worker)

        print(f"[AsyncPipeline] Started with {self.num_workers} workers")

    def stop(self):
        """Stop async processing."""
        self._running = False

        # Clear queues
        while not self.input_queue.empty():
            try:
                self.input_queue.get_nowait()
            except queue.Empty:
                break

        # Wait for workers
        for worker in self._workers:
            worker.join(timeout=1.0)

        self._workers = []
        print("[AsyncPipeline] Stopped")

    def submit(self, frame: np.ndarray) -> bool:
        """
        Submit frame for async processing.

        Args:
            frame: Input frame

        Returns:
            True if submitted, False if queue full
        """
        try:
            self.input_queue.put_nowait(frame)
            return True
        except queue.Full:
            return False

    def get_result(self, timeout: float = 0.1) -> Optional[FrameResult]:
        """
        Get next processed result.

        Args:
            timeout: Wait timeout in seconds

        Returns:
            FrameResult or None if timeout
        """
        try:
            return self.output_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _worker_loop(self):
        """Worker thread main loop."""
        while self._running:
            try:
                frame = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                with self._lock:
                    result = self.pipeline.process_frame(frame)

                try:
                    self.output_queue.put_nowait(result)
                except queue.Full:
                    pass  # Drop result if output queue full

            except Exception as e:
                print(f"[AsyncPipeline] Worker error: {e}")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
