# VeloGuard

**Edge-Optimized Perception System for Autonomous Vehicles & Remote Sensing**

A production-ready computer vision pipeline combining real-time object detection, multi-object tracking, monocular depth estimation, and threat assessment. Supports both automotive perception and geospatial/satellite imagery analysis.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## Features

### Core Perception Pipeline
- **Real-Time Object Detection** - YOLOv11/YOLOv8 with configurable confidence thresholds
- **Multi-Object Tracking** - Kalman filter-based SORT algorithm with Hungarian assignment
- **Monocular Depth Estimation** - Pinhole camera model with object size priors
- **Threat Assessment** - Time-to-Collision (TTC) and collision probability estimation
- **Bird's Eye View** - Real-time top-down scene visualization

### Segmentation & Analysis
- **Instance Segmentation** - YOLO-Seg for real-time object masks
- **Semantic Segmentation** - Land cover classification for remote sensing
- **Mask Generation** - COCO RLE, polygon, and GeoTIFF export formats

### Geospatial Processing
- **Raster Data** - GeoTIFF loading via Rasterio with full CRS support
- **Vector Data** - Shapefile/GeoJSON processing with GeoPandas
- **Spectral Indices** - NDVI, NDWI, EVI, SAVI for vegetation/water analysis
- **Tile Processing** - Memory-efficient large image handling

### Data Pipeline
- **Augmentation** - Geometric, photometric, and domain-specific transforms
- **Parallel Processing** - Multi-threaded dataset augmentation
- **Format Support** - COCO, Pascal VOC, GeoTIFF mask export

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Camera    │────▶│  Detection  │────▶│  Tracking   │────▶│    Depth    │
│   Input     │     │   (YOLO)    │     │  (Kalman)   │     │ Estimation  │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                                                                   │
                    ┌─────────────┐     ┌─────────────┐            │
                    │     BEV     │◀────│   Threat    │◀───────────┘
                    │ Projection  │     │ Assessment  │
                    └─────────────┘     └─────────────┘
```

## Installation

```bash
git clone https://github.com/adxmrxk/VeloGuard.git
cd VeloGuard
pip install -r requirements.txt
```

For geospatial features:
```bash
pip install rasterio geopandas shapely pyproj
# For GDAL: conda install -c conda-forge gdal
```

## Quick Start

### Automotive Perception
```python
from veloguard import PerceptionPipeline

pipeline = PerceptionPipeline(config_path="config.yaml")
result = pipeline.process_frame(frame)

print(f"Detected: {len(result.tracks)} objects")
print(f"Threat Level: {result.scene_summary['scene_threat_level']}")
print(f"FPS: {result.timing['fps']:.1f}")
```

### Geospatial Analysis
```python
from veloguard import RasterLoader, SpectralIndices, SemanticSegmenter

# Load satellite imagery
loader = RasterLoader()
raster = loader.load("sentinel2_scene.tif")

# Calculate vegetation index
nir, red = raster.get_band(3), raster.get_band(2)
ndvi = SpectralIndices.ndvi(nir, red)

# Segment land cover
segmenter = SemanticSegmenter(num_classes=10)
result = segmenter.segment(raster.to_rgb())
```

### Data Augmentation
```python
from veloguard import AugmentationPipeline, AugmentationConfig

config = AugmentationConfig(
    horizontal_flip=True,
    rotation_range=(-15, 15),
    brightness_range=(0.8, 1.2),
)
pipeline = AugmentationPipeline(config)
augmented = pipeline.augment(image, mask)
```

## CLI Usage

```bash
# Process video file
python main.py --video dashcam.mp4 --bev --save

# Live camera feed
python main.py --camera 0

# Single image
python main.py --image scene.jpg

# Run benchmarks
python benchmark.py
```

## Project Structure

```
VeloGuard/
├── main.py                 # CLI entry point
├── config.yaml             # System configuration
├── benchmark.py            # Performance benchmarking
├── export_onnx.py          # ONNX model export
├── requirements.txt
└── veloguard/
    ├── detector.py         # YOLO detection wrapper
    ├── tracker.py          # Multi-object tracking (SORT)
    ├── depth_estimator.py  # Monocular depth estimation
    ├── threat_assessment.py# TTC & risk scoring
    ├── bev_projection.py   # Bird's eye view rendering
    ├── segmentation.py     # Instance & semantic segmentation
    ├── geospatial.py       # Rasterio/GeoPandas integration
    ├── augmentation.py     # Data augmentation pipeline
    ├── mask_generator.py   # Mask creation & export
    ├── inference_engine.py # ONNX Runtime inference
    └── pipeline.py         # Main perception pipeline
```

## Performance

| Module | Time (ms) | Hardware |
|--------|-----------|----------|
| Detection (YOLOv11n) | 8.2 | RTX 3080 |
| Tracking | 0.4 | CPU |
| Depth Estimation | 0.2 | CPU |
| Threat Assessment | 0.3 | CPU |
| BEV Projection | 1.1 | CPU |
| **Total Pipeline** | **~12** | Mixed |

## Configuration

See `config.yaml` for full options:

```yaml
system:
  mode: "automotive"  # automotive, aerial, satellite

detector:
  confidence_threshold: 0.30
  device: "auto"  # auto, cuda, cpu

tracker:
  max_age: 30
  min_hits: 3

threat_assessment:
  ttc_critical: 1.5  # seconds
  ttc_high: 3.0
```

## Key Algorithms

- **Object Detection**: YOLOv11n with NMS post-processing
- **Tracking**: SORT with 8D Kalman state (position, velocity, scale)
- **Depth**: Pinhole camera model with known object priors
- **TTC**: Linear regression on depth history for closing velocity
- **Segmentation**: YOLO-Seg + color-space semantic segmentation

## License

MIT License
