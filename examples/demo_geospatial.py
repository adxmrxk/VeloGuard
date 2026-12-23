"""
VeloGuard Geospatial Analysis Demo
===================================

Demonstrates geospatial capabilities for satellite/aerial imagery.
"""

import sys
from pathlib import Path

# Resolve the repo root from this file, not the working directory, so the
# demo runs from anywhere (python examples/demo_x.py included).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from veloguard import (
    RasterLoader,
    SpectralIndices,
    TileProcessor,
    MaskGenerator,
    MaskExporter,
    SemanticSegmenter,
)


def demo_spectral_indices():
    """Calculate vegetation indices from multi-band imagery."""
    print("=" * 50)
    print("Spectral Index Calculation Demo")
    print("=" * 50)

    # Simulate 4-band satellite imagery (B, G, R, NIR)
    h, w = 256, 256
    blue = np.random.randint(20, 80, (h, w), dtype=np.uint8)
    green = np.random.randint(30, 100, (h, w), dtype=np.uint8)
    red = np.random.randint(20, 90, (h, w), dtype=np.uint8)
    nir = np.random.randint(100, 255, (h, w), dtype=np.uint8)

    print("\n[1] Calculating NDVI (vegetation index)...")
    ndvi = SpectralIndices.ndvi(nir, red)
    print(f"  NDVI range: [{ndvi.min():.2f}, {ndvi.max():.2f}]")
    print(f"  Mean NDVI: {ndvi.mean():.2f}")

    print("\n[2] Calculating NDWI (water index)...")
    ndwi = SpectralIndices.ndwi(green, nir)
    print(f"  NDWI range: [{ndwi.min():.2f}, {ndwi.max():.2f}]")

    print("\n[3] Calculating EVI (enhanced vegetation)...")
    evi = SpectralIndices.evi(nir, red, blue)
    print(f"  EVI range: [{evi.min():.2f}, {evi.max():.2f}]")

    print("\n[4] Calculating SAVI (soil-adjusted)...")
    savi = SpectralIndices.savi(nir, red, l=0.5)
    print(f"  SAVI range: [{savi.min():.2f}, {savi.max():.2f}]")


def demo_tile_processing():
    """Process large imagery in tiles."""
    print("\n" + "=" * 50)
    print("Tile Processing Demo")
    print("=" * 50)

    # Simulate large satellite image
    large_image = np.random.randint(0, 255, (2048, 2048, 3), dtype=np.uint8)

    print(f"\n[1] Input image size: {large_image.shape}")

    processor = TileProcessor(tile_size=512, overlap=64)

    print("[2] Generating tiles...")
    from veloguard.geospatial import GeoRaster, GeoMetadata

    metadata = GeoMetadata(width=2048, height=2048, num_bands=3)
    raster = GeoRaster(data=large_image, metadata=metadata)

    tiles = processor.generate_tiles(raster)
    print(f"  Generated {len(tiles)} tiles")

    print("[3] Processing tiles...")
    processed_tiles = []
    for tile_data, bounds in tiles:
        # Simulate some processing (e.g., contrast enhancement)
        processed = (tile_data * 1.1).clip(0, 255).astype(np.uint8)
        processed_tiles.append((processed, bounds))

    print("[4] Merging tiles...")
    merged = processor.merge_tiles(processed_tiles, (2048, 2048))
    print(f"  Output shape: {merged.shape}")


def demo_land_cover_segmentation():
    """Segment land cover from aerial imagery."""
    print("\n" + "=" * 50)
    print("Land Cover Segmentation Demo")
    print("=" * 50)

    # Create synthetic aerial image with different land cover
    image = np.zeros((512, 512, 3), dtype=np.uint8)

    # Vegetation (green)
    image[0:200, 0:300] = [34, 139, 34]

    # Water (blue)
    image[200:350, 0:200] = [139, 69, 19]

    # Urban (gray)
    image[0:200, 300:512] = [128, 128, 128]

    # Agriculture (light green)
    image[350:512, :] = [144, 238, 144]

    print("\n[1] Initializing semantic segmenter...")
    segmenter = SemanticSegmenter(num_classes=10)

    print("[2] Running segmentation...")
    result = segmenter.segment(image)

    print(f"\n[Results]")
    print(f"  Classes detected: {result.num_classes}")
    print(f"  Processing time: {result.processing_time_ms:.1f}ms")

    for mask in result.masks:
        coverage = mask.area_pixels / (512 * 512) * 100
        print(f"  - {mask.class_name}: {coverage:.1f}% coverage")


def demo_mask_generation():
    """Generate and export segmentation masks."""
    print("\n" + "=" * 50)
    print("Mask Generation Demo")
    print("=" * 50)

    from veloguard import MaskConfig

    config = MaskConfig(
        num_classes=5,
        min_area=50,
        fill_holes=True,
    )

    generator = MaskGenerator(config)

    print("\n[1] Generating mask from polygons...")
    polygons = [
        [(100, 100), (200, 100), (200, 200), (100, 200)],  # Square
        [(300, 150), (400, 100), (400, 250), (300, 200)],  # Quad
    ]
    class_ids = [1, 2]

    mask = generator.from_polygons(polygons, class_ids, (512, 512))
    print(f"  Generated mask shape: {mask.shape}")
    print(f"  Classes: {mask.class_ids}")
    print(f"  Instances: {mask.instance_count}")

    print("\n[2] Generating mask from bounding boxes...")
    bboxes = [(50, 50, 150, 150), (200, 100, 350, 250)]
    mask = generator.from_bboxes(bboxes, [1, 2], (512, 512))
    print(f"  Generated from {len(bboxes)} boxes")

    print("\n[3] Converting to different formats...")
    categorical = mask.to_categorical()
    one_hot = mask.to_one_hot()
    binary = mask.to_binary(class_id=1)
    print(f"  Categorical shape: {categorical.shape}")
    print(f"  One-hot shape: {one_hot.shape}")
    print(f"  Binary shape: {binary.shape}")


if __name__ == "__main__":
    demo_spectral_indices()
    demo_tile_processing()
    demo_land_cover_segmentation()
    demo_mask_generation()
