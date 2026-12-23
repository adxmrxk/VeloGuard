"""
Self-supervised floor appearance model.

The robot labels its own training data. The patch of ground immediately ahead
of the wheels is ground it is about to drive over; once it has driven over that
patch without the cliff sensors firing or the wheels slipping, that patch *was*
safe floor. Those pixels become positive examples, and a model fitted to them
answers "does the rest of the image look like floor I have already proven safe?"

Two properties matter:

* **No labelling.** The training signal comes from driving, so the model
  re-learns automatically moving from carpet to tile, or from sunlight to shade.
* **Open set.** It models only what safe floor looks like. Anything that
  deviates is flagged as unknown, whether or not anyone anticipated it, which
  is what lets an unfamiliar hazard stop the robot instead of being invisible.

The obvious failure mode is learning a hazard as floor by sampling a patch that
was never safe. That is what `confirmed_safe` guards: callers should pass the
verdict from the cliff sensors and wheel encoders rather than assuming success.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from .ground_projection import GroundPlane


@dataclass
class FloorModelConfig:
    """Tuning for the floor appearance model."""

    # Region sampled as known-good floor, in metres ahead of the robot.
    # Deliberately small and close: far enough to be in view, near enough that
    # the robot reaches it within a second or so and can confirm it.
    sample_near_m: float = 0.15
    sample_far_m: float = 0.35
    sample_half_width_m: float = 0.10

    # Classification runs at reduced resolution; the mask is upsampled after.
    # The boundary is smooth, so full resolution buys nothing but latency.
    work_width: int = 160
    work_height: int = 120

    # Gaussian mixture components. A few handles grout lines, wood grain and
    # shading without chasing every speckle.
    n_components: int = 4

    # How many frames of samples to keep. Longer memory is more stable but
    # slower to adapt when the surface genuinely changes.
    history_frames: int = 30
    max_samples_per_frame: int = 1200

    # A pixel counts as floor if its log-likelihood beats this percentile of
    # the training samples' own likelihoods. Lower = more permissive.
    threshold_percentile: float = 2.0

    # Minimum variance added to each mixture component. On a near-uniform
    # surface the fitted variance collapses and the model starts rejecting
    # ordinary sensor noise and video compression blocks as hazards. This sets
    # a floor on how certain it is allowed to become, in units of the
    # normalised 0-1 features.
    min_variance: float = 2e-3

    # Refuse to learn from a sample patch this much worse than the current
    # model, which stops the robot adopting a puddle it is sitting in.
    novelty_reject_factor: float = 3.0

    # Frames before the model is considered usable.
    min_frames_before_valid: int = 3

    @classmethod
    def for_camera(
        cls,
        ground: "GroundPlane",
        half_width_m: float = 0.10,
        **overrides,
    ) -> "FloorModelConfig":
        """
        Build a config whose sample region is actually visible to this camera.

        The default 0.15-0.35 m band suits a camera mounted low and tilted
        down. A camera mounted higher or tilted less cannot see ground that
        close, and the sample region then projects off the bottom of the frame.
        This picks a band inside the visible range instead, taking the nearest
        ground the camera can actually see.

        Args:
            ground: Ground-plane projector for the camera in question.
            half_width_m: Lateral half-width of the sample patch.
            **overrides: Any other FloorModelConfig field to set explicitly.
        """
        nearest = ground.distance_for_row(ground.height - 1)
        if nearest is None:
            raise ValueError(
                "Camera sees no ground at the bottom of the frame; check that "
                "it is tilted downward and that height_m is set."
            )

        # Sit the band just beyond the nearest visible ground, so the robot
        # reaches it within about a second at walking pace.
        near = nearest * 1.1
        far = near + max(0.15, nearest * 0.6)

        return cls(
            sample_near_m=near,
            sample_far_m=far,
            sample_half_width_m=half_width_m,
            **overrides,
        )


class SelfSupervisedFloorModel:
    """
    Learns what safe floor looks like from the robot's own driving.

    Typical use per frame::

        model.update(frame, confirmed_safe=not cliff_sensor_fired)
        floor_mask = model.segment(frame)

    Args:
        ground: Ground-plane projector, used to place the sample region in
            metres rather than in hard-coded pixel offsets.
        config: Tuning parameters.
    """

    def __init__(
        self,
        ground: GroundPlane,
        config: Optional[FloorModelConfig] = None,
    ):
        self.ground = ground
        self.config = config or FloorModelConfig()

        self._samples: Deque[np.ndarray] = deque(maxlen=self.config.history_frames)
        self._gmm = None
        self._threshold: Optional[float] = None
        self._frames_learned = 0
        self._rejected_updates = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        """True once enough confirmed floor has been seen to classify."""
        return (
            self._gmm is not None
            and self._frames_learned >= self.config.min_frames_before_valid
        )

    @property
    def frames_learned(self) -> int:
        return self._frames_learned

    @property
    def rejected_updates(self) -> int:
        """Updates refused as too novel - a hint the robot is somewhere odd."""
        return self._rejected_updates

    # ------------------------------------------------------------------
    # Sample region
    # ------------------------------------------------------------------

    def sample_polygon(self, image_shape: Tuple[int, int]) -> np.ndarray:
        """
        Image-space polygon of the patch treated as known-good floor.

        Defined in metres on the ground and projected into the image, so it
        stays physically meaningful whatever the camera geometry.
        """
        c = self.config
        corners_world = np.array([
            [-c.sample_half_width_m, c.sample_far_m],
            [c.sample_half_width_m, c.sample_far_m],
            [c.sample_half_width_m, c.sample_near_m],
            [-c.sample_half_width_m, c.sample_near_m],
        ])

        u, v, valid = self.ground.ground_to_pixel(
            corners_world[:, 0], corners_world[:, 1]
        )
        if not np.all(valid):
            raise ValueError(
                "Floor sample region does not project in front of the camera. "
                "Check camera height and pitch in the calibration."
            )

        h, w = image_shape[:2]

        # The projection is in the calibration's own pixel scale. Classification
        # runs on a downscaled copy, so rescale to whatever size was asked for.
        u = u * (w / self.ground.width)
        v = v * (h / self.ground.height)

        # Being in front of the camera is not the same as being in shot. A
        # camera tilted up still projects the floor "validly", just off the
        # bottom of the frame - clipping that would silently sample a smear of
        # the image edge instead of the intended patch.
        if v.min() >= h or v.max() < 0 or u.min() >= w or u.max() < 0:
            raise ValueError(
                f"Floor sample region does not project into the image: "
                f"it lands at rows {v.min():.0f}-{v.max():.0f}, columns "
                f"{u.min():.0f}-{u.max():.0f}, outside a {w}x{h} image.\n"
                f"The sample band ({c.sample_near_m:.2f}-{c.sample_far_m:.2f} m "
                f"ahead) is probably outside what this camera can see. "
                f"Fit it automatically with:\n"
                f"    FloorModelConfig.for_camera(ground)"
            )

        pts = np.stack([u, v], axis=1)
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        return pts.astype(np.int32)

    def sample_mask(self, image_shape: Tuple[int, int]) -> np.ndarray:
        """Boolean mask of the sample region."""
        h, w = image_shape[:2]
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, self.sample_polygon(image_shape), 1)
        return mask.astype(bool)

    # ------------------------------------------------------------------
    # Features
    # ------------------------------------------------------------------

    def _features(self, image: np.ndarray) -> np.ndarray:
        """
        Per-pixel appearance features: hue, saturation, value and texture.

        Hue and saturation carry most of the discriminative power indoors
        (a wet patch or a rug differs in colour), while a local standard
        deviation separates smooth floor from busy texture like gravel or cable
        bundles. Returns an (H, W, 4) float32 array scaled to roughly 0-1.
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Local standard deviation via the E[x^2] - E[x]^2 identity
        mean = cv2.blur(gray, (5, 5))
        mean_sq = cv2.blur(gray * gray, (5, 5))
        texture = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))

        return np.dstack([
            hsv[:, :, 0].astype(np.float32) / 179.0,
            hsv[:, :, 1].astype(np.float32) / 255.0,
            hsv[:, :, 2].astype(np.float32) / 255.0,
            np.clip(texture / 64.0, 0.0, 1.0),
        ])

    def _resize_work(self, image: np.ndarray) -> np.ndarray:
        return cv2.resize(
            image,
            (self.config.work_width, self.config.work_height),
            interpolation=cv2.INTER_AREA,
        )

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def update(self, image: np.ndarray, confirmed_safe: bool = True) -> bool:
        """
        Learn from the sample patch of this frame.

        Args:
            image: BGR frame.
            confirmed_safe: Whether the ground just traversed was actually
                safe. Pass False when a cliff sensor fired or the wheels
                slipped, and the frame is skipped rather than poisoning the
                model with an example of a hazard.

        Returns:
            True if the frame was learned from.
        """
        if not confirmed_safe:
            return False

        small = self._resize_work(image)
        feats = self._features(small)
        region = self.sample_mask(small.shape)

        pixels = feats[region]
        if len(pixels) < 20:
            return False

        if len(pixels) > self.config.max_samples_per_frame:
            idx = np.random.choice(
                len(pixels), self.config.max_samples_per_frame, replace=False
            )
            pixels = pixels[idx]

        # Novelty gate: if the patch looks nothing like what we already believe
        # floor to be, assume the robot has driven somewhere it should not have
        # and decline to learn, rather than adopting the hazard as normal.
        if self.is_ready:
            median_score = float(np.median(self._gmm.score_samples(pixels)))
            if median_score < self._threshold - abs(
                self._threshold * (self.config.novelty_reject_factor - 1.0)
            ):
                self._rejected_updates += 1
                return False

        self._samples.append(pixels)
        self._frames_learned += 1
        self._refit()
        return True

    def _refit(self) -> None:
        """Refit the mixture to the accumulated samples."""
        from sklearn.mixture import GaussianMixture

        data = np.concatenate(list(self._samples), axis=0)
        if len(data) < 40:
            return

        n_components = int(min(self.config.n_components, max(1, len(data) // 40)))

        gmm = GaussianMixture(
            n_components=n_components,
            covariance_type="full",
            reg_covar=self.config.min_variance,
            max_iter=60,
            random_state=0,
        )
        gmm.fit(data)

        self._gmm = gmm
        self._threshold = float(
            np.percentile(gmm.score_samples(data), self.config.threshold_percentile)
        )

    def reset(self) -> None:
        """Forget everything learned. Use when the surface changes abruptly."""
        self._samples.clear()
        self._gmm = None
        self._threshold = None
        self._frames_learned = 0
        self._rejected_updates = 0

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def score(self, image: np.ndarray) -> np.ndarray:
        """
        Per-pixel floor confidence in 0-1, at the input image's resolution.

        Returns all zeros before the model is ready, which the caller should
        read as "everything unknown" rather than "everything hazardous".
        """
        h, w = image.shape[:2]
        if not self.is_ready:
            return np.zeros((h, w), np.float32)

        small = self._resize_work(image)
        feats = self._features(small).reshape(-1, 4)

        log_likelihood = self._gmm.score_samples(feats)

        # Map log-likelihood to 0-1 with the learned threshold at 0.5, so the
        # output stays comparable as the model adapts.
        spread = max(abs(self._threshold), 1.0)
        # Clip before the exponential: log-likelihoods far below threshold
        # overflow float64 otherwise, and they all mean the same thing anyway.
        z = np.clip((log_likelihood - self._threshold) / spread, -60.0, 60.0)
        confidence = 1.0 / (1.0 + np.exp(-z))

        conf_small = confidence.reshape(
            self.config.work_height, self.config.work_width
        ).astype(np.float32)

        return cv2.resize(conf_small, (w, h), interpolation=cv2.INTER_LINEAR)

    def segment(
        self,
        image: np.ndarray,
        confidence_threshold: float = 0.5,
        clean: bool = True,
    ) -> np.ndarray:
        """
        Boolean floor mask.

        Args:
            image: BGR frame.
            confidence_threshold: Confidence above which a pixel counts as floor.
            clean: Apply a morphological open/close to remove speckle and fill
                pinholes. Cheap, and it makes the boundary trace far steadier.

        Returns:
            (H, W) bool array, True where the pixel is believed to be safe floor.
        """
        mask = self.score(image) >= confidence_threshold

        if clean and mask.any():
            kernel = np.ones((5, 5), np.uint8)
            m = mask.astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
            mask = m.astype(bool)

        return mask

    def draw_sample_region(
        self,
        image: np.ndarray,
        color: Tuple[int, int, int] = (0, 255, 255),
    ) -> np.ndarray:
        """Overlay the sample polygon, for checking the geometry by eye."""
        out = image.copy()
        cv2.polylines(out, [self.sample_polygon(image.shape)], True, color, 2)
        label = f"learning ({self._frames_learned})" if not self.is_ready else "floor ref"
        pts = self.sample_polygon(image.shape)
        cv2.putText(
            out, label, (int(pts[:, 0].min()), int(pts[:, 1].min()) - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
        )
        return out
