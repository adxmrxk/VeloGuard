"""
Data Augmentation Pipeline for VeloGuard
==========================================

Comprehensive augmentation pipeline for training computer vision models:
- Geometric transformations (rotation, scaling, flipping)
- Photometric augmentations (brightness, contrast, color)
- Specialized augmentations for satellite/aerial imagery
- Synchronized mask augmentation for segmentation tasks
- Large dataset handling with parallel processing

Designed for preparing training data for object detection, segmentation,
and image classification tasks.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Callable, Union, Any
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
import cv2
import logging
import random

logger = logging.getLogger(__name__)


@dataclass
class AugmentationConfig:
    """Configuration for augmentation pipeline."""
    # Geometric transforms
    horizontal_flip: bool = True
    vertical_flip: bool = False
    rotation_range: Tuple[float, float] = (-15, 15)  # degrees
    scale_range: Tuple[float, float] = (0.8, 1.2)
    translation_range: Tuple[float, float] = (-0.1, 0.1)  # fraction of image size
    shear_range: Tuple[float, float] = (-0.1, 0.1)

    # Photometric transforms
    brightness_range: Tuple[float, float] = (0.8, 1.2)
    contrast_range: Tuple[float, float] = (0.8, 1.2)
    saturation_range: Tuple[float, float] = (0.8, 1.2)
    hue_range: Tuple[float, float] = (-0.1, 0.1)

    # Noise and blur
    gaussian_noise_std: float = 0.02
    gaussian_blur_range: Tuple[int, int] = (0, 3)
    motion_blur_range: Tuple[int, int] = (0, 5)

    # Advanced
    random_crop: bool = False
    crop_size: Tuple[int, int] = (512, 512)
    cutout: bool = False
    cutout_size: Tuple[int, int] = (50, 50)
    mixup_alpha: float = 0.0  # 0 = disabled

    # Probabilities
    geometric_prob: float = 0.5
    photometric_prob: float = 0.5
    noise_prob: float = 0.3


@dataclass
class AugmentedSample:
    """An augmented image-mask pair."""
    image: np.ndarray
    mask: Optional[np.ndarray] = None
    bboxes: Optional[List[Tuple[float, float, float, float]]] = None
    class_labels: Optional[List[int]] = None
    transform_params: Dict[str, Any] = field(default_factory=dict)


class GeometricTransforms:
    """Geometric augmentation transforms."""

    @staticmethod
    def horizontal_flip(image: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Flip image horizontally."""
        flipped_image = cv2.flip(image, 1)
        flipped_mask = cv2.flip(mask, 1) if mask is not None else None
        return flipped_image, flipped_mask

    @staticmethod
    def vertical_flip(image: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Flip image vertically."""
        flipped_image = cv2.flip(image, 0)
        flipped_mask = cv2.flip(mask, 0) if mask is not None else None
        return flipped_image, flipped_mask

    @staticmethod
    def rotate(
        image: np.ndarray,
        angle: float,
        mask: Optional[np.ndarray] = None,
        border_mode: int = cv2.BORDER_REFLECT_101,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Rotate image by angle degrees."""
        h, w = image.shape[:2]
        center = (w / 2, h / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        rotated_image = cv2.warpAffine(
            image, matrix, (w, h),
            borderMode=border_mode
        )
        rotated_mask = cv2.warpAffine(
            mask, matrix, (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        ) if mask is not None else None

        return rotated_image, rotated_mask

    @staticmethod
    def scale(
        image: np.ndarray,
        scale_factor: float,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Scale image by factor (maintaining aspect ratio)."""
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale_factor), int(w * scale_factor)

        scaled_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        scaled_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST) if mask is not None else None

        # Crop or pad to original size
        if scale_factor > 1.0:
            # Crop center
            start_h = (new_h - h) // 2
            start_w = (new_w - w) // 2
            scaled_image = scaled_image[start_h:start_h+h, start_w:start_w+w]
            if scaled_mask is not None:
                scaled_mask = scaled_mask[start_h:start_h+h, start_w:start_w+w]
        else:
            # Pad
            pad_h = (h - new_h) // 2
            pad_w = (w - new_w) // 2
            padded_image = np.zeros_like(image) if image.ndim == 2 else np.zeros((h, w, image.shape[2]), dtype=image.dtype)
            padded_image[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = scaled_image
            scaled_image = padded_image
            if scaled_mask is not None:
                padded_mask = np.zeros((h, w), dtype=mask.dtype)
                padded_mask[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = scaled_mask
                scaled_mask = padded_mask

        return scaled_image, scaled_mask

    @staticmethod
    def translate(
        image: np.ndarray,
        tx: float,
        ty: float,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Translate image by tx, ty (fractions of width/height)."""
        h, w = image.shape[:2]
        tx_pixels = int(tx * w)
        ty_pixels = int(ty * h)

        matrix = np.float32([[1, 0, tx_pixels], [0, 1, ty_pixels]])

        translated_image = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        translated_mask = cv2.warpAffine(
            mask, matrix, (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        ) if mask is not None else None

        return translated_image, translated_mask

    @staticmethod
    def affine_transform(
        image: np.ndarray,
        rotation: float = 0,
        scale: float = 1.0,
        shear: float = 0,
        tx: float = 0,
        ty: float = 0,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Apply combined affine transformation."""
        h, w = image.shape[:2]
        center = (w / 2, h / 2)

        # Build transformation matrix
        angle_rad = np.radians(rotation)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

        # Rotation + scale
        matrix = np.array([
            [scale * cos_a, -scale * sin_a + shear, tx * w + center[0] * (1 - scale * cos_a) + center[1] * (scale * sin_a - shear)],
            [scale * sin_a, scale * cos_a + shear, ty * h + center[1] * (1 - scale * cos_a - shear) - center[0] * scale * sin_a]
        ], dtype=np.float32)

        transformed_image = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        transformed_mask = cv2.warpAffine(
            mask, matrix, (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        ) if mask is not None else None

        return transformed_image, transformed_mask

    @staticmethod
    def random_crop(
        image: np.ndarray,
        crop_size: Tuple[int, int],
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Random crop from image."""
        h, w = image.shape[:2]
        crop_h, crop_w = crop_size

        if h <= crop_h or w <= crop_w:
            # Image smaller than crop, pad and return
            return image, mask

        start_h = random.randint(0, h - crop_h)
        start_w = random.randint(0, w - crop_w)

        cropped_image = image[start_h:start_h+crop_h, start_w:start_w+crop_w]
        cropped_mask = mask[start_h:start_h+crop_h, start_w:start_w+crop_w] if mask is not None else None

        return cropped_image, cropped_mask


class PhotometricTransforms:
    """Photometric (color/intensity) augmentation transforms."""

    @staticmethod
    def adjust_brightness(image: np.ndarray, factor: float) -> np.ndarray:
        """Adjust brightness by factor."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    @staticmethod
    def adjust_contrast(image: np.ndarray, factor: float) -> np.ndarray:
        """Adjust contrast by factor."""
        mean = image.mean()
        adjusted = (image.astype(np.float32) - mean) * factor + mean
        return np.clip(adjusted, 0, 255).astype(np.uint8)

    @staticmethod
    def adjust_saturation(image: np.ndarray, factor: float) -> np.ndarray:
        """Adjust saturation by factor."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    @staticmethod
    def adjust_hue(image: np.ndarray, delta: float) -> np.ndarray:
        """Shift hue by delta (-1 to 1)."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + delta * 180) % 180
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    @staticmethod
    def add_gaussian_noise(image: np.ndarray, std: float) -> np.ndarray:
        """Add Gaussian noise."""
        noise = np.random.randn(*image.shape) * std * 255
        noisy = image.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    @staticmethod
    def gaussian_blur(image: np.ndarray, kernel_size: int) -> np.ndarray:
        """Apply Gaussian blur."""
        if kernel_size <= 0:
            return image
        kernel_size = kernel_size * 2 + 1  # Ensure odd
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    @staticmethod
    def motion_blur(image: np.ndarray, kernel_size: int, angle: float = 0) -> np.ndarray:
        """Apply motion blur in specified direction."""
        if kernel_size <= 0:
            return image

        kernel = np.zeros((kernel_size, kernel_size))
        kernel[kernel_size // 2, :] = 1
        kernel = kernel / kernel_size

        # Rotate kernel for angle
        if angle != 0:
            center = (kernel_size / 2, kernel_size / 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1)
            kernel = cv2.warpAffine(kernel, matrix, (kernel_size, kernel_size))

        return cv2.filter2D(image, -1, kernel)

    @staticmethod
    def gamma_correction(image: np.ndarray, gamma: float) -> np.ndarray:
        """Apply gamma correction."""
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255
                         for i in range(256)]).astype(np.uint8)
        return cv2.LUT(image, table)

    @staticmethod
    def clahe(image: np.ndarray, clip_limit: float = 2.0, grid_size: int = 8) -> np.ndarray:
        """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
            lab[:, :, 0] = clahe_obj.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
            return clahe_obj.apply(image)


class SatelliteAugmentations:
    """
    Specialized augmentations for satellite/aerial imagery.

    Includes domain-specific transforms for remote sensing data.
    """

    @staticmethod
    def cloud_shadow_simulation(
        image: np.ndarray,
        intensity: float = 0.3,
        cloud_coverage: float = 0.2,
    ) -> np.ndarray:
        """
        Simulate cloud shadows on imagery.

        Args:
            image: Input image
            intensity: Shadow darkness (0-1)
            cloud_coverage: Fraction of image covered

        Returns:
            Image with simulated cloud shadows
        """
        h, w = image.shape[:2]

        # Generate random cloud shape using Perlin-like noise
        shadow_mask = np.zeros((h, w), dtype=np.float32)

        # Generate multiple elliptical shadows
        num_shadows = int(cloud_coverage * 10) + 1
        for _ in range(num_shadows):
            center_x = random.randint(0, w)
            center_y = random.randint(0, h)
            axis_x = random.randint(w // 10, w // 3)
            axis_y = random.randint(h // 10, h // 3)
            angle = random.randint(0, 180)

            cv2.ellipse(
                shadow_mask,
                (center_x, center_y),
                (axis_x, axis_y),
                angle,
                0, 360,
                1.0,
                -1
            )

        # Blur for soft edges
        shadow_mask = cv2.GaussianBlur(shadow_mask, (51, 51), 0)

        # Apply shadow
        shadow_factor = 1 - (shadow_mask * intensity)
        if len(image.shape) == 3:
            shadow_factor = shadow_factor[:, :, np.newaxis]

        shadowed = (image.astype(np.float32) * shadow_factor).astype(np.uint8)
        return shadowed

    @staticmethod
    def atmospheric_haze(
        image: np.ndarray,
        haze_intensity: float = 0.2,
    ) -> np.ndarray:
        """
        Simulate atmospheric haze.

        Args:
            image: Input image
            haze_intensity: Haze strength (0-1)

        Returns:
            Image with simulated haze
        """
        haze_color = np.array([200, 200, 220], dtype=np.float32)  # Bluish-white

        if len(image.shape) == 2:
            haze_layer = np.full(image.shape, 200, dtype=np.float32)
        else:
            haze_layer = np.full(image.shape, haze_color, dtype=np.float32)

        hazed = cv2.addWeighted(
            image.astype(np.float32), 1 - haze_intensity,
            haze_layer, haze_intensity,
            0
        )
        return np.clip(hazed, 0, 255).astype(np.uint8)

    @staticmethod
    def seasonal_variation(
        image: np.ndarray,
        season: str = "summer",
    ) -> np.ndarray:
        """
        Simulate seasonal color variations (for vegetation analysis).

        Args:
            image: Input image
            season: "spring", "summer", "autumn", "winter"

        Returns:
            Seasonally adjusted image
        """
        season_params = {
            "spring": {"brightness": 1.05, "saturation": 1.1, "hue": 0.02},
            "summer": {"brightness": 1.1, "saturation": 1.15, "hue": 0.0},
            "autumn": {"brightness": 0.95, "saturation": 1.2, "hue": 0.08},
            "winter": {"brightness": 0.9, "saturation": 0.7, "hue": -0.05},
        }

        params = season_params.get(season, season_params["summer"])

        result = PhotometricTransforms.adjust_brightness(image, params["brightness"])
        result = PhotometricTransforms.adjust_saturation(result, params["saturation"])
        result = PhotometricTransforms.adjust_hue(result, params["hue"])

        return result

    @staticmethod
    def sensor_noise(
        image: np.ndarray,
        noise_type: str = "gaussian",
        intensity: float = 0.02,
    ) -> np.ndarray:
        """
        Simulate sensor noise patterns.

        Args:
            image: Input image
            noise_type: "gaussian", "salt_pepper", "speckle"
            intensity: Noise intensity

        Returns:
            Image with sensor noise
        """
        if noise_type == "gaussian":
            return PhotometricTransforms.add_gaussian_noise(image, intensity)

        elif noise_type == "salt_pepper":
            noisy = image.copy()
            num_salt = int(intensity * image.size * 0.5)
            num_pepper = int(intensity * image.size * 0.5)

            # Salt
            coords = [np.random.randint(0, i - 1, num_salt) for i in image.shape[:2]]
            noisy[coords[0], coords[1]] = 255

            # Pepper
            coords = [np.random.randint(0, i - 1, num_pepper) for i in image.shape[:2]]
            noisy[coords[0], coords[1]] = 0

            return noisy

        elif noise_type == "speckle":
            noise = np.random.randn(*image.shape) * intensity
            noisy = image.astype(np.float32) * (1 + noise)
            return np.clip(noisy, 0, 255).astype(np.uint8)

        return image


class AugmentationPipeline:
    """
    Complete augmentation pipeline for training data preparation.

    Applies a configurable sequence of augmentations to images and masks.
    Supports parallel processing for large datasets.
    """

    def __init__(self, config: Optional[AugmentationConfig] = None):
        """
        Initialize pipeline.

        Args:
            config: Augmentation configuration
        """
        self.config = config or AugmentationConfig()
        self.geometric = GeometricTransforms()
        self.photometric = PhotometricTransforms()
        self.satellite = SatelliteAugmentations()

    def augment(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        bboxes: Optional[List[Tuple[float, float, float, float]]] = None,
    ) -> AugmentedSample:
        """
        Apply augmentations to an image-mask pair.

        Args:
            image: Input image (H, W, C) BGR
            mask: Optional segmentation mask (H, W)
            bboxes: Optional bounding boxes [(x1, y1, x2, y2), ...]

        Returns:
            AugmentedSample with transformed data
        """
        aug_image = image.copy()
        aug_mask = mask.copy() if mask is not None else None
        transform_params = {}

        # Geometric transforms
        if random.random() < self.config.geometric_prob:
            aug_image, aug_mask, geo_params = self._apply_geometric(aug_image, aug_mask)
            transform_params.update(geo_params)

        # Photometric transforms (only apply to image, not mask)
        if random.random() < self.config.photometric_prob:
            aug_image, photo_params = self._apply_photometric(aug_image)
            transform_params.update(photo_params)

        # Noise
        if random.random() < self.config.noise_prob:
            aug_image, noise_params = self._apply_noise(aug_image)
            transform_params.update(noise_params)

        # Random crop
        if self.config.random_crop:
            aug_image, aug_mask = self.geometric.random_crop(
                aug_image, self.config.crop_size, aug_mask
            )
            transform_params["crop"] = self.config.crop_size

        # Cutout
        if self.config.cutout and random.random() < 0.5:
            aug_image = self._apply_cutout(aug_image)
            transform_params["cutout"] = True

        return AugmentedSample(
            image=aug_image,
            mask=aug_mask,
            bboxes=bboxes,  # TODO: transform bboxes
            transform_params=transform_params,
        )

    def _apply_geometric(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Dict]:
        """Apply geometric transforms."""
        params = {}

        # Horizontal flip
        if self.config.horizontal_flip and random.random() < 0.5:
            image, mask = self.geometric.horizontal_flip(image, mask)
            params["h_flip"] = True

        # Vertical flip
        if self.config.vertical_flip and random.random() < 0.5:
            image, mask = self.geometric.vertical_flip(image, mask)
            params["v_flip"] = True

        # Rotation
        if self.config.rotation_range[1] > 0:
            angle = random.uniform(*self.config.rotation_range)
            image, mask = self.geometric.rotate(image, angle, mask)
            params["rotation"] = angle

        # Scale
        if self.config.scale_range != (1.0, 1.0):
            scale = random.uniform(*self.config.scale_range)
            image, mask = self.geometric.scale(image, scale, mask)
            params["scale"] = scale

        # Translation
        if self.config.translation_range != (0, 0):
            tx = random.uniform(*self.config.translation_range)
            ty = random.uniform(*self.config.translation_range)
            image, mask = self.geometric.translate(image, tx, ty, mask)
            params["translation"] = (tx, ty)

        return image, mask, params

    def _apply_photometric(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Apply photometric transforms."""
        params = {}

        # Brightness
        if self.config.brightness_range != (1.0, 1.0):
            factor = random.uniform(*self.config.brightness_range)
            image = self.photometric.adjust_brightness(image, factor)
            params["brightness"] = factor

        # Contrast
        if self.config.contrast_range != (1.0, 1.0):
            factor = random.uniform(*self.config.contrast_range)
            image = self.photometric.adjust_contrast(image, factor)
            params["contrast"] = factor

        # Saturation
        if self.config.saturation_range != (1.0, 1.0):
            factor = random.uniform(*self.config.saturation_range)
            image = self.photometric.adjust_saturation(image, factor)
            params["saturation"] = factor

        # Hue
        if self.config.hue_range != (0, 0):
            delta = random.uniform(*self.config.hue_range)
            image = self.photometric.adjust_hue(image, delta)
            params["hue"] = delta

        return image, params

    def _apply_noise(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Apply noise/blur transforms."""
        params = {}

        # Gaussian noise
        if self.config.gaussian_noise_std > 0 and random.random() < 0.5:
            image = self.photometric.add_gaussian_noise(image, self.config.gaussian_noise_std)
            params["gaussian_noise"] = self.config.gaussian_noise_std

        # Gaussian blur
        if self.config.gaussian_blur_range[1] > 0 and random.random() < 0.3:
            kernel_size = random.randint(*self.config.gaussian_blur_range)
            image = self.photometric.gaussian_blur(image, kernel_size)
            params["gaussian_blur"] = kernel_size

        # Motion blur
        if self.config.motion_blur_range[1] > 0 and random.random() < 0.2:
            kernel_size = random.randint(*self.config.motion_blur_range)
            angle = random.uniform(0, 360)
            image = self.photometric.motion_blur(image, kernel_size, angle)
            params["motion_blur"] = (kernel_size, angle)

        return image, params

    def _apply_cutout(self, image: np.ndarray) -> np.ndarray:
        """Apply cutout (random erasing)."""
        h, w = image.shape[:2]
        cut_h, cut_w = self.config.cutout_size

        y = random.randint(0, h - cut_h)
        x = random.randint(0, w - cut_w)

        image[y:y+cut_h, x:x+cut_w] = 0
        return image

    def augment_batch(
        self,
        images: List[np.ndarray],
        masks: Optional[List[np.ndarray]] = None,
        num_workers: int = 4,
    ) -> List[AugmentedSample]:
        """
        Augment a batch of images in parallel.

        Args:
            images: List of input images
            masks: Optional list of masks
            num_workers: Number of parallel workers

        Returns:
            List of AugmentedSample
        """
        if masks is None:
            masks = [None] * len(images)

        def augment_single(args):
            img, msk = args
            return self.augment(img, msk)

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            results = list(executor.map(augment_single, zip(images, masks)))

        return results


class DatasetAugmentor:
    """
    Augment entire datasets with disk I/O handling.

    Processes large image datasets efficiently with:
    - Parallel processing
    - Progress tracking
    - Memory-efficient streaming
    """

    def __init__(
        self,
        pipeline: AugmentationPipeline,
        output_dir: Union[str, Path],
        augmentations_per_image: int = 5,
    ):
        """
        Initialize dataset augmentor.

        Args:
            pipeline: Augmentation pipeline to use
            output_dir: Directory for augmented outputs
            augmentations_per_image: Number of augmented versions per input
        """
        self.pipeline = pipeline
        self.output_dir = Path(output_dir)
        self.augmentations_per_image = augmentations_per_image

        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "images").mkdir(exist_ok=True)
        (self.output_dir / "masks").mkdir(exist_ok=True)

    def process_dataset(
        self,
        image_paths: List[Path],
        mask_paths: Optional[List[Path]] = None,
        num_workers: int = 4,
    ) -> Dict[str, int]:
        """
        Process entire dataset with augmentations.

        Args:
            image_paths: Paths to input images
            mask_paths: Paths to corresponding masks
            num_workers: Parallel workers

        Returns:
            Statistics dict
        """
        from tqdm import tqdm

        if mask_paths is None:
            mask_paths = [None] * len(image_paths)

        stats = {"processed": 0, "generated": 0, "errors": 0}

        for img_path, mask_path in tqdm(zip(image_paths, mask_paths), total=len(image_paths)):
            try:
                # Load image
                image = cv2.imread(str(img_path))
                if image is None:
                    stats["errors"] += 1
                    continue

                # Load mask
                mask = None
                if mask_path is not None:
                    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

                # Generate augmentations
                for i in range(self.augmentations_per_image):
                    sample = self.pipeline.augment(image, mask)

                    # Save augmented image
                    stem = img_path.stem
                    suffix = img_path.suffix
                    out_img_path = self.output_dir / "images" / f"{stem}_aug{i}{suffix}"
                    cv2.imwrite(str(out_img_path), sample.image)

                    # Save augmented mask
                    if sample.mask is not None:
                        out_mask_path = self.output_dir / "masks" / f"{stem}_aug{i}.png"
                        cv2.imwrite(str(out_mask_path), sample.mask)

                    stats["generated"] += 1

                stats["processed"] += 1

            except Exception as e:
                logger.error(f"Error processing {img_path}: {e}")
                stats["errors"] += 1

        return stats
