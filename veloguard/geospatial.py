"""
Geospatial Data Module for VeloGuard
=====================================

Provides geospatial data handling capabilities:
- GeoTIFF and raster data loading via Rasterio
- Vector data support via GeoPandas
- Coordinate Reference System (CRS) transformations
- Multi-band satellite/aerial imagery processing
- Georeferenced output generation

Designed for remote sensing, GIS, and Earth observation applications.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Union, Any
from pathlib import Path
import numpy as np
import cv2
import logging

logger = logging.getLogger(__name__)


@dataclass
class GeoMetadata:
    """Geospatial metadata for a raster image."""
    crs: Optional[str] = None           # Coordinate Reference System (e.g., "EPSG:4326")
    transform: Optional[Tuple] = None   # Affine transform (6 coefficients)
    bounds: Optional[Tuple[float, float, float, float]] = None  # (left, bottom, right, top)
    resolution: Optional[Tuple[float, float]] = None  # (x_res, y_res) in CRS units
    nodata: Optional[float] = None      # NoData value
    width: int = 0
    height: int = 0
    num_bands: int = 0
    dtype: str = "uint8"
    driver: str = "GTiff"

    @property
    def pixel_size(self) -> Optional[Tuple[float, float]]:
        """Get pixel size in CRS units."""
        if self.transform is not None:
            return (abs(self.transform[0]), abs(self.transform[4]))
        return self.resolution

    def pixel_to_geo(self, col: int, row: int) -> Tuple[float, float]:
        """Convert pixel coordinates to geographic coordinates."""
        if self.transform is None:
            return (float(col), float(row))

        # Affine transform: x = a*col + b*row + c, y = d*col + e*row + f
        a, b, c, d, e, f = self.transform[:6]
        x = a * col + b * row + c
        y = d * col + e * row + f
        return (x, y)

    def geo_to_pixel(self, x: float, y: float) -> Tuple[int, int]:
        """Convert geographic coordinates to pixel coordinates."""
        if self.transform is None:
            return (int(x), int(y))

        a, b, c, d, e, f = self.transform[:6]
        # Inverse affine transform
        det = a * e - b * d
        if abs(det) < 1e-10:
            return (0, 0)

        col = (e * (x - c) - b * (y - f)) / det
        row = (a * (y - f) - d * (x - c)) / det
        return (int(col), int(row))


@dataclass
class GeoRaster:
    """A georeferenced raster image."""
    data: np.ndarray                    # Image data (H, W) or (H, W, C) or (C, H, W)
    metadata: GeoMetadata               # Geospatial metadata
    band_names: List[str] = field(default_factory=list)
    band_descriptions: List[str] = field(default_factory=list)

    def to_rgb(self, red_band: int = 0, green_band: int = 1, blue_band: int = 2) -> np.ndarray:
        """Convert to RGB image for visualization."""
        if self.data.ndim == 2:
            # Single band - create grayscale RGB
            return cv2.cvtColor(self.data.astype(np.uint8), cv2.COLOR_GRAY2RGB)

        if self.data.ndim == 3:
            if self.data.shape[0] < self.data.shape[2]:
                # Channels first (C, H, W) -> (H, W, C)
                data = np.transpose(self.data, (1, 2, 0))
            else:
                data = self.data

            # Select RGB bands
            num_bands = data.shape[2]
            r = data[:, :, min(red_band, num_bands - 1)]
            g = data[:, :, min(green_band, num_bands - 1)]
            b = data[:, :, min(blue_band, num_bands - 1)]

            # Normalize to 0-255
            rgb = np.stack([r, g, b], axis=-1)
            if rgb.dtype != np.uint8:
                rgb = self._normalize_to_uint8(rgb)

            # Convert RGB to BGR for OpenCV
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        return self.data

    def _normalize_to_uint8(self, data: np.ndarray) -> np.ndarray:
        """Normalize data to uint8 range."""
        data = data.astype(np.float32)
        # Clip outliers using percentiles
        p2, p98 = np.percentile(data, (2, 98))
        data = np.clip(data, p2, p98)
        data = ((data - p2) / (p98 - p2 + 1e-10) * 255).astype(np.uint8)
        return data

    def get_band(self, band_index: int) -> np.ndarray:
        """Get a single band."""
        if self.data.ndim == 2:
            return self.data
        elif self.data.shape[0] < self.data.shape[2]:
            return self.data[band_index]
        else:
            return self.data[:, :, band_index]


class RasterLoader:
    """
    Load and process geospatial raster data.

    Supports GeoTIFF, JPEG2000, and other GDAL-compatible formats.
    Handles multi-band imagery from satellites (Sentinel, Landsat, etc.).
    """

    def __init__(self, use_rasterio: bool = True):
        """
        Initialize raster loader.

        Args:
            use_rasterio: Prefer rasterio over GDAL (if available)
        """
        self.use_rasterio = use_rasterio
        self._rasterio_available = self._check_rasterio()
        self._gdal_available = self._check_gdal()

    def _check_rasterio(self) -> bool:
        """Check if rasterio is available."""
        try:
            import rasterio
            return True
        except ImportError:
            return False

    def _check_gdal(self) -> bool:
        """Check if GDAL is available."""
        try:
            from osgeo import gdal
            return True
        except ImportError:
            return False

    def load(self, path: Union[str, Path]) -> GeoRaster:
        """
        Load a georeferenced raster file.

        Args:
            path: Path to raster file (GeoTIFF, JP2, etc.)

        Returns:
            GeoRaster with data and metadata
        """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Raster file not found: {path}")

        if self._rasterio_available and self.use_rasterio:
            return self._load_with_rasterio(path)
        elif self._gdal_available:
            return self._load_with_gdal(path)
        else:
            # Fallback to OpenCV. This silently loses CRS, transform and
            # bounds, so say so rather than returning a GeoRaster that only
            # looks georeferenced.
            logger.warning(
                "Neither rasterio nor GDAL is available: reading %s as a plain "
                "image. CRS, transform and bounds will be empty. "
                "Install with: pip install rasterio",
                path.name,
            )
            return self._load_with_opencv(path)

    def _load_with_rasterio(self, path: Path) -> GeoRaster:
        """Load raster using rasterio."""
        import rasterio

        with rasterio.open(path) as src:
            data = src.read()  # (bands, height, width)

            metadata = GeoMetadata(
                crs=str(src.crs) if src.crs else None,
                transform=src.transform.to_gdal() if src.transform else None,
                bounds=src.bounds if src.bounds else None,
                resolution=(src.res[0], src.res[1]) if src.res else None,
                nodata=src.nodata,
                width=src.width,
                height=src.height,
                num_bands=src.count,
                dtype=str(src.dtypes[0]),
                driver=src.driver,
            )

            band_names = [src.descriptions[i] or f"Band_{i+1}"
                         for i in range(src.count)]
            band_descriptions = list(src.descriptions) if src.descriptions else []

        return GeoRaster(
            data=data,
            metadata=metadata,
            band_names=band_names,
            band_descriptions=band_descriptions,
        )

    def _load_with_gdal(self, path: Path) -> GeoRaster:
        """Load raster using GDAL."""
        from osgeo import gdal

        ds = gdal.Open(str(path))
        if ds is None:
            raise IOError(f"GDAL could not open: {path}")

        # Read all bands
        bands = []
        for i in range(1, ds.RasterCount + 1):
            band = ds.GetRasterBand(i)
            bands.append(band.ReadAsArray())
        data = np.stack(bands, axis=0)

        # Get geotransform
        gt = ds.GetGeoTransform()

        metadata = GeoMetadata(
            crs=ds.GetProjection(),
            transform=gt,
            bounds=(gt[0], gt[3] + gt[5] * ds.RasterYSize,
                   gt[0] + gt[1] * ds.RasterXSize, gt[3]),
            resolution=(gt[1], -gt[5]),
            nodata=ds.GetRasterBand(1).GetNoDataValue(),
            width=ds.RasterXSize,
            height=ds.RasterYSize,
            num_bands=ds.RasterCount,
            dtype=str(data.dtype),
            driver=ds.GetDriver().ShortName,
        )

        ds = None  # Close dataset

        return GeoRaster(data=data, metadata=metadata)

    def _load_with_opencv(self, path: Path) -> GeoRaster:
        """Fallback loader using OpenCV (no geospatial metadata)."""
        data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

        if data is None:
            raise IOError(f"Could not read image: {path}")

        # Convert to channels-first if multi-band
        if data.ndim == 3:
            data = np.transpose(data, (2, 0, 1))

        metadata = GeoMetadata(
            width=data.shape[-1],
            height=data.shape[-2] if data.ndim > 1 else 1,
            num_bands=data.shape[0] if data.ndim == 3 else 1,
            dtype=str(data.dtype),
        )

        return GeoRaster(data=data, metadata=metadata)

    def save(
        self,
        raster: GeoRaster,
        path: Union[str, Path],
        compress: bool = True,
    ):
        """
        Save a GeoRaster to file.

        Args:
            raster: GeoRaster to save
            path: Output path
            compress: Use compression (LZW for GeoTIFF)
        """
        path = Path(path)

        if self._rasterio_available and self.use_rasterio:
            self._save_with_rasterio(raster, path, compress)
        elif self._gdal_available:
            self._save_with_gdal(raster, path, compress)
        else:
            # Fallback to OpenCV
            cv2.imwrite(str(path), raster.to_rgb())

    def _save_with_rasterio(
        self,
        raster: GeoRaster,
        path: Path,
        compress: bool,
    ):
        """Save using rasterio."""
        import rasterio
        from rasterio.transform import Affine

        data = raster.data
        if data.ndim == 2:
            data = data[np.newaxis, :, :]

        count, height, width = data.shape

        # Build transform from metadata
        transform = None
        if raster.metadata.transform:
            gt = raster.metadata.transform
            transform = Affine(gt[1], gt[2], gt[0], gt[4], gt[5], gt[3])

        kwargs = {
            "driver": "GTiff",
            "width": width,
            "height": height,
            "count": count,
            "dtype": data.dtype,
            "crs": raster.metadata.crs,
            "transform": transform,
        }

        if compress:
            kwargs["compress"] = "lzw"

        if raster.metadata.nodata is not None:
            kwargs["nodata"] = raster.metadata.nodata

        with rasterio.open(path, "w", **kwargs) as dst:
            dst.write(data)

    def _save_with_gdal(self, raster: GeoRaster, path: Path, compress: bool):
        """Save using GDAL."""
        from osgeo import gdal, osr

        data = raster.data
        if data.ndim == 2:
            data = data[np.newaxis, :, :]

        count, height, width = data.shape

        # Map numpy dtype to GDAL dtype
        dtype_map = {
            "uint8": gdal.GDT_Byte,
            "uint16": gdal.GDT_UInt16,
            "int16": gdal.GDT_Int16,
            "uint32": gdal.GDT_UInt32,
            "int32": gdal.GDT_Int32,
            "float32": gdal.GDT_Float32,
            "float64": gdal.GDT_Float64,
        }
        gdal_dtype = dtype_map.get(str(data.dtype), gdal.GDT_Float32)

        options = ["COMPRESS=LZW"] if compress else []
        driver = gdal.GetDriverByName("GTiff")
        ds = driver.Create(str(path), width, height, count, gdal_dtype, options)

        if raster.metadata.transform:
            ds.SetGeoTransform(raster.metadata.transform)

        if raster.metadata.crs:
            srs = osr.SpatialReference()
            srs.ImportFromWkt(raster.metadata.crs)
            ds.SetProjection(srs.ExportToWkt())

        for i in range(count):
            band = ds.GetRasterBand(i + 1)
            band.WriteArray(data[i])
            if raster.metadata.nodata is not None:
                band.SetNoDataValue(raster.metadata.nodata)

        ds = None  # Close and flush


class VectorLoader:
    """
    Load and process geospatial vector data.

    Supports Shapefile, GeoJSON, GeoPackage, and other OGR formats.
    Uses GeoPandas for data manipulation.
    """

    def __init__(self):
        self._geopandas_available = self._check_geopandas()

    def _check_geopandas(self) -> bool:
        """Check if geopandas is available."""
        try:
            import geopandas
            return True
        except ImportError:
            return False

    def load(self, path: Union[str, Path]) -> Any:
        """
        Load vector data.

        Args:
            path: Path to vector file (Shapefile, GeoJSON, etc.)

        Returns:
            GeoDataFrame with vector data
        """
        if not self._geopandas_available:
            raise ImportError("GeoPandas required for vector data. Install with: pip install geopandas")

        import geopandas as gpd
        return gpd.read_file(path)

    def save(self, gdf: Any, path: Union[str, Path], driver: Optional[str] = None):
        """
        Save vector data to file.

        Args:
            gdf: GeoDataFrame to save
            path: Output path
            driver: Output driver (auto-detected from extension if None)
        """
        path = Path(path)

        # Auto-detect driver
        if driver is None:
            ext = path.suffix.lower()
            driver_map = {
                ".shp": "ESRI Shapefile",
                ".geojson": "GeoJSON",
                ".json": "GeoJSON",
                ".gpkg": "GPKG",
            }
            driver = driver_map.get(ext, "GeoJSON")

        gdf.to_file(path, driver=driver)

    def rasterize(
        self,
        gdf: Any,
        reference_raster: GeoRaster,
        attribute: Optional[str] = None,
        all_touched: bool = False,
    ) -> np.ndarray:
        """
        Rasterize vector features to match a reference raster.

        Args:
            gdf: GeoDataFrame with features
            reference_raster: Reference raster for extent and resolution
            attribute: Attribute to burn as pixel value (None = binary mask)
            all_touched: Include all pixels touched by geometry

        Returns:
            Rasterized array matching reference raster dimensions
        """
        if not self._geopandas_available:
            raise ImportError("GeoPandas required for rasterization")

        try:
            from rasterio.features import rasterize
            from rasterio.transform import Affine
        except ImportError:
            raise ImportError("Rasterio required for rasterization")

        meta = reference_raster.metadata

        # Build transform
        if meta.transform:
            gt = meta.transform
            transform = Affine(gt[1], gt[2], gt[0], gt[4], gt[5], gt[3])
        else:
            transform = None

        # Prepare shapes with values
        if attribute is not None:
            shapes = ((geom, value) for geom, value in zip(gdf.geometry, gdf[attribute]))
        else:
            shapes = ((geom, 1) for geom in gdf.geometry)

        # Rasterize
        rasterized = rasterize(
            shapes,
            out_shape=(meta.height, meta.width),
            transform=transform,
            all_touched=all_touched,
            dtype=np.float32,
        )

        return rasterized


class CRSTransformer:
    """
    Coordinate Reference System transformations.

    Handles projections between different CRS (WGS84, UTM, etc.).
    """

    def __init__(self):
        self._pyproj_available = self._check_pyproj()

    def _check_pyproj(self) -> bool:
        """Check if pyproj is available."""
        try:
            import pyproj
            return True
        except ImportError:
            return False

    def transform_coords(
        self,
        x: Union[float, np.ndarray],
        y: Union[float, np.ndarray],
        from_crs: str,
        to_crs: str,
    ) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
        """
        Transform coordinates between CRS.

        Args:
            x: X coordinates (longitude or easting)
            y: Y coordinates (latitude or northing)
            from_crs: Source CRS (e.g., "EPSG:4326")
            to_crs: Target CRS (e.g., "EPSG:32618")

        Returns:
            Transformed (x, y) coordinates
        """
        if not self._pyproj_available:
            raise ImportError("pyproj required for CRS transformation")

        import pyproj

        transformer = pyproj.Transformer.from_crs(
            from_crs, to_crs, always_xy=True
        )
        return transformer.transform(x, y)

    def reproject_raster(
        self,
        raster: GeoRaster,
        target_crs: str,
        resolution: Optional[Tuple[float, float]] = None,
    ) -> GeoRaster:
        """
        Reproject a raster to a new CRS.

        Args:
            raster: Input GeoRaster
            target_crs: Target CRS
            resolution: Target resolution (optional)

        Returns:
            Reprojected GeoRaster
        """
        try:
            import rasterio
            from rasterio.warp import calculate_default_transform, reproject, Resampling
        except ImportError:
            raise ImportError("Rasterio required for reprojection")

        src_crs = raster.metadata.crs
        if src_crs is None:
            raise ValueError("Source raster has no CRS defined")

        data = raster.data
        if data.ndim == 2:
            data = data[np.newaxis, :, :]

        count, src_height, src_width = data.shape

        # Calculate transform
        transform, width, height = calculate_default_transform(
            src_crs, target_crs,
            src_width, src_height,
            *raster.metadata.bounds,
            resolution=resolution,
        )

        # Prepare output array
        dst_data = np.zeros((count, height, width), dtype=data.dtype)

        # Reproject each band
        for i in range(count):
            reproject(
                source=data[i],
                destination=dst_data[i],
                src_transform=rasterio.transform.from_bounds(
                    *raster.metadata.bounds, src_width, src_height
                ),
                src_crs=src_crs,
                dst_transform=transform,
                dst_crs=target_crs,
                resampling=Resampling.bilinear,
            )

        # Update metadata
        new_metadata = GeoMetadata(
            crs=target_crs,
            transform=transform.to_gdal(),
            bounds=rasterio.transform.array_bounds(height, width, transform),
            resolution=(transform[0], -transform[4]),
            nodata=raster.metadata.nodata,
            width=width,
            height=height,
            num_bands=count,
            dtype=str(dst_data.dtype),
            driver="GTiff",
        )

        return GeoRaster(
            data=dst_data,
            metadata=new_metadata,
            band_names=raster.band_names,
            band_descriptions=raster.band_descriptions,
        )


class TileProcessor:
    """
    Process large rasters in tiles.

    Useful for handling satellite imagery that exceeds memory limits.
    """

    def __init__(self, tile_size: int = 512, overlap: int = 64):
        """
        Initialize tile processor.

        Args:
            tile_size: Size of each tile (pixels)
            overlap: Overlap between tiles (for seamless processing)
        """
        self.tile_size = tile_size
        self.overlap = overlap

    def generate_tiles(
        self,
        raster: GeoRaster,
    ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Generate tiles from a raster.

        Args:
            raster: Input GeoRaster

        Yields:
            Tuples of (tile_data, (row, col, height, width))
        """
        data = raster.data
        if data.ndim == 3 and data.shape[0] < data.shape[2]:
            # Channels first -> channels last for processing
            data = np.transpose(data, (1, 2, 0))

        h, w = data.shape[:2]
        stride = self.tile_size - self.overlap

        tiles = []
        for row in range(0, h, stride):
            for col in range(0, w, stride):
                # Calculate tile bounds
                row_end = min(row + self.tile_size, h)
                col_end = min(col + self.tile_size, w)

                # Extract tile
                tile = data[row:row_end, col:col_end]

                # Pad if necessary
                if tile.shape[0] < self.tile_size or tile.shape[1] < self.tile_size:
                    padded = np.zeros(
                        (self.tile_size, self.tile_size, *tile.shape[2:]),
                        dtype=tile.dtype
                    )
                    padded[:tile.shape[0], :tile.shape[1]] = tile
                    tile = padded

                tiles.append((tile, (row, col, row_end - row, col_end - col)))

        return tiles

    def merge_tiles(
        self,
        tiles: List[Tuple[np.ndarray, Tuple[int, int, int, int]]],
        output_shape: Tuple[int, int],
    ) -> np.ndarray:
        """
        Merge processed tiles back into a single raster.

        Args:
            tiles: List of (tile_data, bounds) tuples
            output_shape: Shape of output (H, W)

        Returns:
            Merged array
        """
        h, w = output_shape
        sample_tile = tiles[0][0]

        if sample_tile.ndim == 2:
            output = np.zeros((h, w), dtype=sample_tile.dtype)
        else:
            output = np.zeros((h, w, sample_tile.shape[-1]), dtype=sample_tile.dtype)

        # Count for averaging overlaps
        counts = np.zeros((h, w), dtype=np.float32)

        for tile, (row, col, tile_h, tile_w) in tiles:
            # Extract valid portion
            valid_tile = tile[:tile_h, :tile_w]

            if output.ndim == 2:
                output[row:row+tile_h, col:col+tile_w] += valid_tile
            else:
                output[row:row+tile_h, col:col+tile_w] += valid_tile

            counts[row:row+tile_h, col:col+tile_w] += 1

        # Average overlapping regions
        counts = np.maximum(counts, 1)
        if output.ndim == 2:
            output = output / counts
        else:
            output = output / counts[:, :, np.newaxis]

        return output.astype(sample_tile.dtype)


# Spectral index calculations for remote sensing
class SpectralIndices:
    """
    Calculate common spectral indices from multi-band imagery.

    Supports indices like NDVI, NDWI, EVI for vegetation and water analysis.
    """

    @staticmethod
    def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
        """
        Normalized Difference Vegetation Index.

        NDVI = (NIR - Red) / (NIR + Red)

        Args:
            nir: Near-infrared band
            red: Red band

        Returns:
            NDVI values (-1 to 1)
        """
        nir = nir.astype(np.float32)
        red = red.astype(np.float32)
        denominator = nir + red
        ndvi = np.where(denominator > 0, (nir - red) / denominator, 0)
        return np.clip(ndvi, -1, 1)

    @staticmethod
    def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
        """
        Normalized Difference Water Index.

        NDWI = (Green - NIR) / (Green + NIR)

        Args:
            green: Green band
            nir: Near-infrared band

        Returns:
            NDWI values (-1 to 1)
        """
        green = green.astype(np.float32)
        nir = nir.astype(np.float32)
        denominator = green + nir
        ndwi = np.where(denominator > 0, (green - nir) / denominator, 0)
        return np.clip(ndwi, -1, 1)

    @staticmethod
    def evi(
        nir: np.ndarray,
        red: np.ndarray,
        blue: np.ndarray,
        gain: float = 2.5,
        c1: float = 6.0,
        c2: float = 7.5,
        l: float = 1.0,
    ) -> np.ndarray:
        """
        Enhanced Vegetation Index.

        EVI = G * (NIR - Red) / (NIR + C1*Red - C2*Blue + L)

        Args:
            nir, red, blue: Spectral bands
            gain, c1, c2, l: EVI coefficients

        Returns:
            EVI values
        """
        nir = nir.astype(np.float32)
        red = red.astype(np.float32)
        blue = blue.astype(np.float32)

        denominator = nir + c1 * red - c2 * blue + l
        # np.where evaluates both branches, so guard the divide itself to
        # avoid a divide-by-zero warning on masked-out pixels.
        with np.errstate(divide='ignore', invalid='ignore'):
            evi = np.where(
                denominator > 0,
                gain * (nir - red) / np.where(denominator > 0, denominator, 1),
                0
            )
        return np.clip(evi, -1, 1)

    @staticmethod
    def savi(
        nir: np.ndarray,
        red: np.ndarray,
        l: float = 0.5,
    ) -> np.ndarray:
        """
        Soil Adjusted Vegetation Index.

        SAVI = ((NIR - Red) / (NIR + Red + L)) * (1 + L)

        Args:
            nir: Near-infrared band
            red: Red band
            l: Soil brightness correction factor

        Returns:
            SAVI values
        """
        nir = nir.astype(np.float32)
        red = red.astype(np.float32)

        denominator = nir + red + l
        savi = np.where(
            denominator > 0,
            ((nir - red) / denominator) * (1 + l),
            0
        )
        return np.clip(savi, -1, 1)
