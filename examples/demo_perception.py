"""
VeloGuard Perception Demo
==========================

Demonstrates the complete perception pipeline with visualization.
"""

import sys
from pathlib import Path

# Resolve the repo root from this file, not the working directory, so the
# demo runs from anywhere (python examples/demo_x.py included).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from veloguard import (
    PerceptionPipeline,
    YOLOSegmenter,
    AugmentationPipeline,
    AugmentationConfig,
)


def demo_perception_pipeline():
    """Run perception pipeline on sample image."""
    print("=" * 50)
    print("VeloGuard Perception Pipeline Demo")
    print("=" * 50)

    # Create synthetic test image
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[:] = (100, 120, 80)  # Road color

    # Add some rectangles to simulate vehicles
    cv2.rectangle(image, (400, 300), (550, 400), (40, 40, 180), -1)  # Car
    cv2.rectangle(image, (700, 350), (800, 420), (50, 50, 200), -1)  # Car
    cv2.rectangle(image, (200, 280), (280, 450), (80, 80, 220), -1)  # Truck

    print("\n[1] Initializing perception pipeline...")
    pipeline = PerceptionPipeline()

    print("[2] Processing frame...")
    result = pipeline.process_frame(image)

    print(f"\n[Results]")
    print(f"  - Detections: {len(result.detections)}")
    print(f"  - Tracked objects: {len(result.tracks)}")
    print(f"  - Processing time: {result.timing['total_ms']:.1f}ms")
    print(f"  - FPS: {result.timing['fps']:.1f}")

    if result.scene_summary:
        print(f"  - Scene threat: {result.scene_summary.get('scene_threat_level', 'N/A')}")

    print("\nDemo complete!")


def demo_segmentation():
    """Run segmentation on sample image."""
    print("\n" + "=" * 50)
    print("VeloGuard Segmentation Demo")
    print("=" * 50)

    # Create test image
    image = np.zeros((512, 512, 3), dtype=np.uint8)
    cv2.circle(image, (256, 256), 100, (0, 255, 0), -1)  # Green circle
    cv2.rectangle(image, (50, 50), (150, 150), (255, 0, 0), -1)  # Blue rect

    print("\n[1] Initializing segmenter...")
    try:
        segmenter = YOLOSegmenter(confidence_threshold=0.25)
        print("[2] Running segmentation...")
        result = segmenter.segment(image)
        print(f"\n[Results]")
        print(f"  - Instances found: {result.num_instances}")
        print(f"  - Processing time: {result.processing_time_ms:.1f}ms")
    except Exception as e:
        print(f"  Segmentation skipped (model not available): {e}")


def demo_augmentation():
    """Demonstrate data augmentation."""
    print("\n" + "=" * 50)
    print("VeloGuard Augmentation Demo")
    print("=" * 50)

    # Create test image and mask
    image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[64:192, 64:192] = 1

    print("\n[1] Configuring augmentation pipeline...")
    config = AugmentationConfig(
        horizontal_flip=True,
        rotation_range=(-30, 30),
        scale_range=(0.8, 1.2),
        brightness_range=(0.7, 1.3),
    )

    pipeline = AugmentationPipeline(config)

    print("[2] Generating augmented samples...")
    for i in range(3):
        result = pipeline.augment(image, mask)
        transforms = list(result.transform_params.keys())
        print(f"  Sample {i+1}: applied {transforms}")

    print("\nAugmentation demo complete!")


if __name__ == "__main__":
    demo_perception_pipeline()
    demo_segmentation()
    demo_augmentation()
