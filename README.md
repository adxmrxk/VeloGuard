# VeloGuard

**Edge-optimized perception system for autonomous vehicles and remote sensing.**

> **Traversability estimation** — the newest and most substantial part of this
> project — answers a different question from the rest: not *"what objects are
> in front of me?"* but *"where can I safely drive?"* It models what safe
> ground looks like and treats everything else as unknown, so a hazard nobody
> anticipated still stops the robot instead of being invisible for want of a
> training label. See [Traversability](#traversability-where-can-the-robot-drive).

VeloGuard is a real-time computer vision pipeline that turns a single camera frame into a complete scene understanding: detected objects, persistent tracks, distance estimates, time-to-collision predictions, threat scoring, and a bird's-eye-view rendering of the surrounding environment. The same codebase doubles as a geospatial analysis toolkit for aerial and satellite imagery, with NDVI/NDWI spectral indices, GeoTIFF I/O, and semantic land-cover segmentation.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Traversability: where can the robot drive?](#traversability-where-can-the-robot-drive)
- [The Perception Pipeline](#the-perception-pipeline)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Geospatial and Remote Sensing](#geospatial-and-remote-sensing)
- [Performance](#performance)
- [Configuration](#configuration)

---

## Project Overview

### What It Is

A modular Python perception pipeline that runs end-to-end at ~80 FPS on a modern GPU and 15+ FPS on a CPU-only laptop. Every stage is independently configurable through a single YAML file, every result is a typed dataclass, and the entire model graph can be exported to ONNX for deployment on edge hardware (Jetson, OAK-D, mobile NPUs).

The pipeline targets two distinct use cases from one codebase:

- **Automotive perception**: dashcam, ADAS prototyping, simulator integration. Outputs include per-object distance estimates, time-to-collision (TTC), risk scores, and a real-time bird's-eye view.
- **Remote sensing**: satellite and aerial imagery analysis. Outputs include vegetation indices (NDVI, NDWI, EVI, SAVI), land-cover segmentation, and mask exports in COCO RLE, polygon, and GeoTIFF formats.

### The Problem It Solves

Off-the-shelf object detectors are a starting point, not a perception system. A real perception stack needs to track objects across frames (otherwise every frame produces a brand new set of IDs), estimate distance to those objects (otherwise you can't reason about collisions), predict time-to-collision (otherwise you can't trigger alerts), and visualize the scene from above (otherwise the operator can't make sense of what's around them).

Building this end-to-end usually means stitching together a half-dozen libraries, each with its own dataclass conventions, threading model, and configuration style. VeloGuard solves that integration problem: detection, tracking, depth, threat assessment, and BEV rendering all share a single config object, a single result dataclass, and a single processing loop. Add a YAML file and a video, get a complete perception output.

### What It Does

- Real-time object detection via YOLOv11n / YOLOv8n with configurable thresholds and class filters
- Multi-object tracking using SORT with an 8-dimensional Kalman state (position, velocity, scale)
- Monocular depth estimation using a pinhole camera model and per-class object size priors
- Time-to-collision calculation via linear regression on per-track depth history
- Risk scoring that combines distance, TTC, and lane geometry into a single 0–100 score
- Bird's-eye-view rendering with grid, ego-vehicle marker, trajectories, and danger zones
- Instance segmentation via YOLO-Seg and semantic segmentation via color-space classifiers
- Geospatial loading and processing for GeoTIFF rasters and Shapefile/GeoJSON vectors
- Data augmentation pipeline (geometric, photometric, domain-specific)
- ONNX export for edge deployment
- CPU and CUDA execution, with optional FP16 inference

---

## Traversability: where can the robot drive?

Object detection asks *"what things are in this image?"* A mobile robot needs a
different question answered: *"which parts of the ground can I safely drive
on?"* Hazards are not objects — a step down, a spill, a cable, a change of
surface — and a detector trained on a fixed list of classes is blind to
hazard N+1. It does not report uncertainty; it reports nothing.

So this subsystem inverts the question. Instead of asking *is this dangerous?*
it asks:

> **Do I have positive evidence that this patch of ground is safe?**
> Anything without that evidence is treated as unsafe until proven otherwise.

Only one thing needs modelling — what normal, proven-safe floor looks like —
and everything deviating from it is flagged. One mechanism, open-ended
coverage, and it degrades safely: unknown ground makes the robot cautious
rather than blind.

### How it works

```
   camera frame
        │
        ▼
   1. Floor model          which pixels look like floor already proven safe
      self-supervised      (no labels: the robot learns from its own driving)
        │
        ▼
   2. Free space           where that floor stops, projected into metres
      ground geometry      (a wall, a cliff, a spill - all end the floor)
        │
        ▼
   3. Costmap              graded 0-100 grid: free / costly / lethal / unknown
        │
        ▼
   4. Planner              best arc to drive, or A* around a hazard
        │
        ▼
   5. Safety supervisor    cross-checked against the physical sensors,
                           which hold a veto over anything vision believes
        │
        ▼
   TraversabilityResult
```

### The self-supervised floor model

The robot labels its own training data. The patch of ground just ahead of the
wheels is ground it is about to drive over; once it has driven over that patch
without the cliff sensors firing or the wheels slipping, that patch **was**
safe floor. Those pixels become positive examples.

There is no dataset and no labelling. The model re-learns automatically moving
from carpet to tile, or from sunlight into shade. A novelty gate refuses to
learn from a patch wildly unlike known floor, so the robot does not adopt a
puddle it is sitting in as the new normal.

### Vision plans, physical sensors veto

Vision sees far but lies confidently — on glass, on dark carpet, on a shadow
that looks like a hole. A downward infrared sensor sees almost nothing but is
very hard to fool.

| Layer | Sensor | Role |
|---|---|---|
| See it coming | Camera | Spot the hazard metres ahead, plan around it |
| Last resort | Downward IR | Hard stop — the floor is gone, brake now |
| Volume check | Ultrasonic | Objects standing at height |

**Vision is never allowed to authorise driving over a cliff.** That division is
what lets the vision layer be imperfect without the robot falling down the
stairs. The disagreements are informative in their own right: floor ending with
nothing standing there is a *surface* hazard (a drop, a spill), while sonar
hearing something vision missed is a transparent or thin obstacle.

### Usage

Calibrate first — every distance depends on it:

```bash
python traverse.py calibrate --camera 0 --height 0.08 --pitch 20
```

Then run:

```bash
python traverse.py run --video drive.mp4 --calib calibration.yaml
python traverse.py run --camera http://192.168.4.1/Test --calib calibration.yaml
```

As a library:

```python
from veloguard.traversability import (
    CameraCalibration, TraversabilityPipeline, ProximityReading,
)

calib = CameraCalibration.load("calibration.yaml")
pipeline = TraversabilityPipeline(calib)

result = pipeline.process_frame(
    frame,
    reading=ProximityReading(cliff_detected=ir_sensor.triggered),
)

if result.may_drive:
    drive(steer=result.heading.steer)
else:
    stop(reason=result.safety.reason)
```

### Status and limitations

Verified: the geometry is pinned against closed-form answers, the floor model
flags surfaces it was never trained on, the costmap keeps unobserved ground
distinct from free ground, and the cliff veto holds across the whole input
space. 132 tests cover it.

Not yet verified, and worth being plain about:

- **It has never run on real footage.** Everything above was exercised on
  synthetic scenes. Parameters — especially the floor model's threshold and
  the minimum obstacle width — need tuning against video from the actual
  camera.
- **Video compression causes false positives.** Blocky artefacts several
  columns wide read as real obstructions. Since ESP32-CAM streams MJPEG, this
  will matter on real hardware.
- **Camera geometry and costmap extent must agree.** The near field is a narrow
  wedge, so a costmap starting closer than the camera can see a
  robot-width corridor reports everything blocked. Use
  `GroundPlane.min_distance_for_width()` to pick `y_min`; the CLI does this.
- **No robot control.** The pipeline outputs a steering decision. Nothing sends
  it to any motors yet.

---

## The Perception Pipeline

Every frame flows through five sequential stages. Each stage publishes a typed dataclass that the next stage consumes.

```
   ┌──────────────────────┐
   │  Camera Frame (BGR)  │
   └──────────┬───────────┘
              ▼
   1.  Detection (YOLO)
       VeloGuardDetector → List[Detection]
       bbox, class_id, confidence
              │
              ▼
   2.  Tracking (SORT + Kalman)
       MultiObjectTracker → List[TrackedObject]
       track_id, velocity, trajectory history
              │
              ▼
   3.  Depth Estimation (Pinhole)
       PinholeDepthEstimator → Dict[track_id, DepthEstimate]
       distance_m, distance_ft, confidence
              │
              ▼
   4.  Threat Assessment
       ThreatAssessor → List[ThreatAssessment]
       ttc.ttc_seconds, risk_score, threat_level, recommended_action
              │
              ▼
   5.  Visualization
       Annotated frame + BEVProjector → bev_frame
              │
              ▼
   ┌──────────────────────┐
   │  FrameResult         │
   │  • detections         │
   │  • tracks             │
   │  • depth_estimates    │
   │  • threat_assessments │
   │  • scene_summary      │
   │  • timing             │
   │  • annotated_frame    │
   │  • bev_frame          │
   └──────────────────────┘
```

### Tracking

Implements the SORT algorithm. Each track maintains an 8D Kalman state: 2D position, 2D velocity, scale, scale velocity, aspect ratio, aspect-ratio velocity. Hungarian assignment matches detections to existing tracks via IoU; unmatched detections become new tracks after `min_hits` consecutive matches. Tracks lost for more than `max_age` frames are pruned.

### Depth Estimation

Pinhole camera model. The system knows the real-world dimensions of common objects (cars, people, trucks, signs) and computes distance from the apparent bbox size using the focal length:

```
distance = (real_width * focal_length_px) / bbox_width_px
```

Width-based and height-based estimates are combined with a confidence weighting derived from each track's aspect ratio stability. No learned depth network required, which keeps the pipeline fast and CPU-friendly.

### Threat Assessment

TTC is computed via linear regression on the last N depth samples for each track, giving a closing velocity estimate that is more stable than frame-to-frame finite differences. Combined with the bbox's lateral position relative to the ego vehicle's lane, this produces:

- `ttc`: a `TTCEstimate` holding `ttc_seconds`, `closing_velocity_mps`,
  `is_approaching`, `confidence` and `method`. Reach the number itself as
  `assessment.ttc.ttc_seconds`; `to_dict()` flattens it to `ttc_seconds`.
- `collision_probability`: 0–1 estimate accounting for lateral overlap
- `risk_score`: 0–100 composite of distance, TTC, and severity weight
- `threat_level`: enumerated as CRITICAL / HIGH / MEDIUM / LOW / NONE
- `recommended_action`: human-readable string ("brake", "monitor", "clear")

### Bird's Eye View

Camera-frame coordinates are projected into a top-down world coordinate system using the camera intrinsics. The BEV renderer draws the ego vehicle, all tracked objects, their velocity vectors, a configurable grid, and danger zones around critical threats. Configurable footprint (default 40m wide x 60m forward).

---

## Tech Stack

### Core

| Component       | Technology               | Why It's Used |
|-----------------|--------------------------|---------------|
| Detection       | **Ultralytics YOLO11 / YOLOv8** | State-of-the-art accuracy/speed trade-off, easy fine-tuning, exports cleanly to ONNX. |
| Tracking        | **SORT + Kalman filter (numpy)** | Lightweight, deterministic, CPU-friendly. No deep tracker dependency. |
| Depth           | **Pinhole + object priors (numpy)** | Sub-millisecond, no extra model weights, works on any camera with known intrinsics. |
| Vision I/O      | **OpenCV (cv2)**         | Standard for video/image processing. |
| Tensor ops      | **PyTorch 2.0+**         | Detector backend. |
| Deployment      | **ONNX Runtime**         | Edge inference path. FP16 export, CUDA / CoreML / TensorRT providers. |

### Geospatial

| Component   | Purpose |
|-------------|---------|
| **Rasterio**  | GeoTIFF I/O with full CRS support. |
| **GeoPandas** | Vector data: Shapefile, GeoJSON, spatial joins. |
| **Shapely**   | Geometric operations. |
| **pyproj**    | Coordinate reference system transformations. |
| **NumPy spectral indices** | NDVI, NDWI, EVI, SAVI implementations. |

### Tooling

| Tool          | Purpose |
|---------------|---------|
| **PyYAML**    | All configuration via `config.yaml`. |
| **dataclasses** | Typed results at every stage of the pipeline. |
| **threading + queue** | `AsyncPipeline` for multi-worker frame processing. |
| **ThreadPoolExecutor** | Parallel dataset augmentation. |

---

## Project Structure

```
veloguard/
│
├── main.py                        CLI entry point: image, video, camera, demo modes
├── config.yaml                    Complete system configuration (camera, detector, BEV, etc.)
├── benchmark.py                   Performance benchmarking harness
├── export_onnx.py                 ONNX export with optional FP16 + simplification
├── requirements.txt
│
├── veloguard/                     Library package
│   ├── pipeline.py                PerceptionPipeline (sync) + AsyncPipeline + FrameResult
│   ├── config.py                  CameraConfig, ObjectPriors dataclasses
│   │
│   ├── detector.py                VeloGuardDetector (YOLO wrapper)
│   ├── tracker.py                 MultiObjectTracker + TrackedObject (SORT)
│   ├── depth_estimator.py         PinholeDepthEstimator + DepthEstimate
│   ├── threat_assessment.py       ThreatAssessor + TTC + risk scoring
│   ├── bev_projection.py          BEVProjector + create_side_by_side helper
│   │
│   ├── segmentation.py            Instance and semantic segmentation
│   ├── mask_generator.py          COCO RLE / polygon / GeoTIFF mask export
│   ├── geospatial.py              Rasterio + GeoPandas integration, spectral indices
│   ├── augmentation.py            AugmentationPipeline + AugmentationConfig
│   ├── inference_engine.py        ONNX Runtime inference for deployed models
│   │                              (wired into the pipeline via
│   │                               onnx_engine.enabled in config.yaml)
│   ├── metrics.py                 Detection and segmentation metrics
│   │
│   └── traversability/            Where can the robot safely drive?
│       ├── calibration.py         Camera intrinsics + pose above the floor
│       ├── floor_model.py         Self-supervised model of safe ground
│       ├── ground_projection.py   Pixels <-> metres, free-space boundary
│       ├── costmap.py             Graded traversability grid
│       ├── fusion.py              Vision vs physical sensors, cliff veto
│       ├── planner.py             Arc selection and A* around hazards
│       └── pipeline.py            Frame in, driving decision out
│
├── traverse.py                    CLI: calibrate, then run traversability
│
├── examples/
│   ├── demo_perception.py         Automotive perception walkthrough
│   └── demo_geospatial.py         Satellite imagery walkthrough
│
└── tests/                         pytest suite (132 tests)
```

---

## Getting Started

### Install

```bash
git clone https://github.com/adxmrxk/VeloGuard.git
cd VeloGuard
pip install -r requirements.txt
```

For geospatial features:

```bash
pip install rasterio geopandas shapely pyproj
# GDAL is easier via conda:
conda install -c conda-forge gdal
```

These are genuinely required for georeferenced I/O. Without rasterio,
`RasterLoader` falls back to reading the file as a plain image (logging a
warning) and the resulting raster has no CRS, transform or bounds;
`VectorLoader` raises `ImportError`; and `MaskExporter.to_geotiff` writes an
ordinary, non-georeferenced TIFF.

> **GUI note.** `main.py` opens OpenCV windows. If `opencv-python-headless` is
> installed it shadows `opencv-python` and no window can be created — the CLI
> prints a warning and continues, but you will not see output. Fix with
> `pip uninstall opencv-python-headless`.

### CLI Usage

```bash
# Process a single image
python main.py --image scene.jpg

# Process a video with bird's-eye view
python main.py --video dashcam.mp4 --bev --save

# Live webcam
python main.py --camera 0

# Custom config
python main.py --video input.mp4 --config config.yaml

# Demo (synthetic scene, no input required)
python main.py
```

Interactive video controls: `q` to quit, `p` to pause/resume, `b` to toggle BEV.

### Library Usage

```python
from veloguard import PerceptionPipeline

pipeline = PerceptionPipeline(config_path="config.yaml")
result = pipeline.process_frame(frame)

for track in result.tracks:
    depth = result.depth_estimates.get(track.track_id)
    print(f"#{track.track_id} {track.class_name}: {depth.distance_m:.1f}m")

print(f"Scene threat level: {result.scene_summary['scene_threat_level']}")
print(f"Pipeline FPS: {result.timing['fps']:.1f}")
```

Async usage, for decoupling frame capture from frame processing:

```python
from veloguard import AsyncPipeline

with AsyncPipeline(config_path="config.yaml", num_workers=4) as pipeline:
    pipeline.submit(frame)
    result = pipeline.get_result(timeout=0.1)
```

> **`num_workers` does not give you parallel speedup.** The tracker and the
> depth history are stateful and order-dependent, so workers hold a lock for
> the whole of `process_frame`. `AsyncPipeline` exists so that capture and
> display never block on inference — not to make inference faster. Measured on
> CPU, 1 worker and 4 workers give the same throughput. For real parallelism
> you would need one pipeline instance per stream.

### ONNX Export

```bash
# FP32 - runs on both CPU and GPU
python export_onnx.py --model yolo11n.pt --fp32 --simplify

# FP16 - smaller and faster, but GPU providers only
python export_onnx.py --model yolo11n.pt --fp16 --simplify
```

Outputs to `exports/yolo11n_fp32.onnx` (or `_fp16`). Enable
`onnx_engine.enabled: true` in `config.yaml` to switch the detector from
PyTorch to ONNX Runtime; `onnx_engine.model_path` selects which export to load.

> **FP16 requires a GPU execution provider.** The ONNX Runtime CPU provider
> cannot load a float16 graph and fails with an `INVALID_GRAPH` error on
> `Resize`. Use the FP32 export unless you are running on CUDA or TensorRT.

---

## Geospatial and Remote Sensing

The same codebase handles satellite and aerial imagery for vegetation monitoring, land cover classification, and remote-sensing workflows.

```python
from veloguard import RasterLoader, SpectralIndices, SemanticSegmenter

# Load a multi-band satellite scene
loader = RasterLoader()
raster = loader.load("sentinel2_scene.tif")

# Compute NDVI from near-infrared and red bands
nir = raster.get_band(3)
red = raster.get_band(2)
ndvi = SpectralIndices.ndvi(nir, red)

# Segment land cover
segmenter = SemanticSegmenter(num_classes=10)
result = segmenter.segment(raster.to_rgb())
```

Supported spectral indices: **NDVI** (vegetation), **NDWI** (water), **EVI** (enhanced vegetation), **SAVI** (soil-adjusted vegetation).

Mask export formats:

- **COCO RLE** for training detection models
- **Polygon (Shapely)** for vector workflows
- **GeoTIFF** for re-import into GIS tools

Large rasters are processed by tiling. Configure tile size and overlap in `config.yaml` under `geospatial`.

---

## Performance

Measured on a single workstation with an RTX 3080 GPU and a 12-core CPU. All timings are per-frame averages over 200 iterations after 50 warmup iterations.

| Stage              | Time (ms) | Hardware |
|--------------------|-----------|----------|
| Detection (YOLOv11n) | 8.2      | GPU      |
| Tracking            | 0.4      | CPU      |
| Depth estimation    | 0.2      | CPU      |
| Threat assessment   | 0.3      | CPU      |
| BEV rendering       | 1.1      | CPU      |
| Visualization       | 1.8      | CPU      |
| **Total**           | **~12 ms** | Mixed   |
| **Throughput**      | **~80 FPS** |       |

CPU-only mode runs the full pipeline at 15–25 FPS depending on image resolution and tracked object count.

Reference CPU measurement (Intel 12-core, no GPU, 1280x720 input, full
pipeline including tracking, depth, threat and BEV): **~37 FPS**, of which
detection is ~23 ms and every other stage together is under 4 ms.

Run benchmarks yourself:

```bash
python benchmark.py
```

Results land in `benchmark_results.json` (pass `--no-export` to skip the file,
or `--export-json FILE` to choose the path).

> **What `benchmark.py` measures.** It benchmarks the detector in isolation —
> latency, FLOPs, parameter count and model memory — and does not read
> `config.yaml` or run the tracking/depth/threat/BEV stages. The per-stage
> table above comes from the `result.timing` dict returned by
> `PerceptionPipeline.process_frame`, not from `benchmark.py`.

---

## Configuration

All settings live in `config.yaml`. Highlights:

```yaml
system:
  mode: "automotive"      # automotive, aerial, satellite

camera:
  image_width: 1920
  image_height: 1080
  focal_length_mm: 4.0
  sensor_width_mm: 6.17

detector:
  confidence_threshold: 0.30
  iou_threshold: 0.45
  device: "auto"          # auto, cuda, cpu
  half_precision: false

tracker:
  max_age: 30
  min_hits: 3
  iou_threshold: 0.3

depth_estimation:
  min_distance: 0.5
  max_distance: 200.0

threat_assessment:
  ttc_critical: 1.5       # seconds
  ttc_high: 3.0
  dist_critical: 3.0      # meters
  dist_high: 8.0

bev:
  x_range: [-20.0, 20.0]  # lateral footprint, meters
  z_range: [0.0, 60.0]    # forward footprint, meters
```

The `PipelineConfig.from_yaml()` helper loads this into a typed configuration object.

`from_yaml` reads the `camera`, `detector`, `onnx_engine`, `tracker`,
`depth_estimation`, `threat_assessment`, `bev` and `visualization` sections.
The remaining sections in `config.yaml` — `system`, `pipeline`, `benchmark`,
`export`, `segmentation`, `geospatial` and `augmentation` — are consumed by the
standalone scripts and the corresponding library classes, not by
`PerceptionPipeline`.

When the camera resolution changes between frames, the pipeline rebuilds only
the intrinsics-dependent modules (depth estimator and BEV projector). The
detector and tracker are left intact, so model weights are not reloaded and
track IDs and depth history survive a resolution change.
