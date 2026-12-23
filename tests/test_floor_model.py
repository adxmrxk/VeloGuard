"""
Tests for the self-supervised floor model.

The central claim being tested is the open-set one: the model is trained only
on floor, and must still flag surfaces it has never seen, without anyone having
labelled them as hazards.
"""

import numpy as np
import pytest

from veloguard.traversability.calibration import CameraCalibration
from veloguard.traversability.floor_model import (
    FloorModelConfig,
    SelfSupervisedFloorModel,
)
from veloguard.traversability.ground_projection import GroundPlane


@pytest.fixture
def ground():
    """Robot camera: 8 cm up, tilted 20 degrees down, 640x480."""
    calib = CameraCalibration(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0,
        image_width=640, image_height=480,
        height_m=0.08, pitch_deg=20.0,
    )
    return GroundPlane(calib)


@pytest.fixture
def model(ground):
    return SelfSupervisedFloorModel(ground, FloorModelConfig(history_frames=8))


# ----------------------------------------------------------------------
# Scene synthesis
# ----------------------------------------------------------------------

def make_floor(color=(120, 110, 100), noise=4, size=(480, 640), seed=0):
    """A plausible uniform floor with mild sensor noise."""
    rng = np.random.default_rng(seed)
    img = np.zeros((*size, 3), np.uint8)
    img[:, :] = color
    return np.clip(
        img.astype(np.int16) + rng.normal(0, noise, img.shape), 0, 255
    ).astype(np.uint8)


def add_patch(image, color, top, bottom, left, right, noise=4, seed=1):
    """Paste a differently-coloured region, e.g. a spill or a rug."""
    rng = np.random.default_rng(seed)
    out = image.copy()
    patch = np.zeros((bottom - top, right - left, 3), np.int16)
    patch[:, :] = color
    patch = patch + rng.normal(0, noise, patch.shape)
    out[top:bottom, left:right] = np.clip(patch, 0, 255).astype(np.uint8)
    return out


def train(model, frames=6, **kw):
    """Feed the model several frames of clean floor."""
    for i in range(frames):
        model.update(make_floor(seed=i, **kw))
    return model


# ----------------------------------------------------------------------
# Sample region geometry
# ----------------------------------------------------------------------

def test_sample_region_sits_below_horizon_and_centred(model, ground):
    """
    The learning patch must be floor, not sky, and centred on the robot's path.

    It is legitimately wide: at 8 cm camera height, a +/-10 cm patch 15 cm ahead
    subtends a very large angle, so it fills much of the frame's width.
    """
    poly = model.sample_polygon((480, 640))

    assert poly.shape == (4, 2)
    assert poly[:, 1].min() > ground.horizon_v(), "must be below the horizon"
    assert poly[:, 1].max() > 240, "near edge should be low in the frame"

    centre_x = poly[:, 0].mean()
    assert 250 < centre_x < 390, "sample region should be roughly centred"


def test_sample_region_is_nearer_at_the_bottom(model):
    """The trapezoid's near edge must sit lower in the image than its far edge."""
    poly = model.sample_polygon((480, 640))
    far_edge_rows = sorted(poly[:, 1])[:2]
    near_edge_rows = sorted(poly[:, 1])[2:]

    assert min(near_edge_rows) > max(far_edge_rows)


def test_sample_region_scales_with_image_size(ground):
    """Same physical patch, smaller image, proportionally smaller polygon."""
    small_ground = GroundPlane(ground.calib, image_size=(320, 240))
    big = SelfSupervisedFloorModel(ground).sample_polygon((480, 640))
    small = SelfSupervisedFloorModel(small_ground).sample_polygon((240, 320))

    assert small[:, 1].mean() == pytest.approx(big[:, 1].mean() / 2, rel=0.05)


def test_impossible_geometry_is_rejected():
    """A camera pitched up cannot see the floor ahead; say so, don't guess."""
    calib = CameraCalibration(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0,
        image_width=640, image_height=480,
        height_m=0.08, pitch_deg=-30.0,  # tilted upward
    )
    model = SelfSupervisedFloorModel(GroundPlane(calib))

    with pytest.raises(ValueError, match="does not project into the image"):
        model.sample_polygon((480, 640))


def test_geometry_error_suggests_the_auto_fit(ground):
    """A misconfigured sample band should name the fix, not just complain."""
    calib = CameraCalibration(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0,
        image_width=640, image_height=480,
        height_m=0.08, pitch_deg=-30.0,
    )
    model = SelfSupervisedFloorModel(GroundPlane(calib))

    with pytest.raises(ValueError, match="for_camera"):
        model.sample_polygon((480, 640))


def test_for_camera_fits_a_visible_band():
    """
    A camera mounted higher cannot see 0.15 m ahead, so the default band is
    unusable. for_camera should place it inside the visible range instead.
    """
    calib = CameraCalibration(
        fx=320.0, fy=320.0, cx=160.0, cy=120.0,
        image_width=320, image_height=240,
        height_m=0.25, pitch_deg=12.0,
    )
    g = GroundPlane(calib)
    nearest = g.distance_for_row(g.height - 1)

    config = FloorModelConfig.for_camera(g)

    assert config.sample_near_m > nearest, "band must start inside the visible range"
    assert config.sample_far_m > config.sample_near_m

    # And the resulting region must actually project into the frame
    model = SelfSupervisedFloorModel(g, config)
    poly = model.sample_polygon((240, 320))
    assert poly[:, 1].max() < 240


# ----------------------------------------------------------------------
# Learning lifecycle
# ----------------------------------------------------------------------

def test_not_ready_before_training(model):
    assert not model.is_ready
    assert model.frames_learned == 0


def test_becomes_ready_after_a_few_frames(model):
    train(model, frames=5)
    assert model.is_ready
    assert model.frames_learned == 5


def test_unconfirmed_frames_are_not_learned(model):
    """If the ground was not verified safe, it must not become training data."""
    for i in range(5):
        learned = model.update(make_floor(seed=i), confirmed_safe=False)
        assert learned is False

    assert model.frames_learned == 0
    assert not model.is_ready


def test_score_is_zero_before_ready(model):
    """An untrained model reports 'unknown everywhere', not 'floor everywhere'."""
    score = model.score(make_floor())
    assert score.shape == (480, 640)
    assert np.all(score == 0.0)


def test_reset_clears_learning(model):
    train(model, frames=5)
    assert model.is_ready

    model.reset()
    assert not model.is_ready
    assert model.frames_learned == 0


# ----------------------------------------------------------------------
# The open-set claim
# ----------------------------------------------------------------------

def test_familiar_floor_scores_high(model):
    """Floor matching what was learned should be confidently floor."""
    train(model, frames=6)

    mask = model.segment(make_floor(seed=99))
    assert mask.mean() > 0.9, "consistent floor should be almost entirely floor"


@pytest.mark.parametrize("hazard_color,label", [
    ((30, 30, 35), "dark patch (spill or hole)"),
    ((200, 190, 180), "bright patch (glare or tile)"),
    ((60, 140, 70), "green patch (grass or mat)"),
    ((140, 60, 160), "purple patch (unclassifiable object)"),
])
def test_unseen_surfaces_are_flagged(model, hazard_color, label):
    """
    The model never saw any of these and was never told they are hazards.
    It must still refuse to call them floor - that is the whole design.
    """
    train(model, frames=6)

    scene = add_patch(make_floor(seed=50), hazard_color, 300, 460, 200, 440)
    mask = model.segment(scene)

    hazard_region = mask[310:450, 210:430]
    assert hazard_region.mean() < 0.25, f"{label} should not be classified as floor"


def test_floor_elsewhere_survives_a_hazard(model):
    """Flagging a patch must not poison the rest of the frame."""
    train(model, frames=6)

    scene = add_patch(make_floor(seed=50), (30, 30, 35), 300, 460, 250, 390)
    mask = model.segment(scene)

    # Columns well clear of the patch should still read as floor
    assert mask[300:460, 0:150].mean() > 0.8
    assert mask[300:460, 490:640].mean() > 0.8


def test_novelty_gate_refuses_to_learn_a_hazard(model):
    """
    If the sample patch is suddenly nothing like known floor, the model should
    decline the update rather than adopting the hazard as normal.
    """
    train(model, frames=6)
    before = model.frames_learned

    # An entirely different surface filling the frame, including the patch
    alien = make_floor(color=(20, 200, 40), seed=7)
    for _ in range(3):
        model.update(alien, confirmed_safe=True)

    assert model.rejected_updates > 0, "novelty gate should have fired"
    assert model.frames_learned == before, "no alien frames should be learned"


def test_model_adapts_to_a_genuinely_new_floor_after_reset(model):
    """Reset then relearn is the supported way to change surface."""
    train(model, frames=6)
    new_floor = make_floor(color=(20, 200, 40), seed=7)

    model.reset()
    for i in range(6):
        model.update(make_floor(color=(20, 200, 40), seed=i))

    assert model.is_ready
    assert model.segment(new_floor).mean() > 0.9


# ----------------------------------------------------------------------
# Output shape and hygiene
# ----------------------------------------------------------------------

def test_score_matches_input_resolution(model, ground):
    train(model, frames=5)

    for size in ((480, 640), (240, 320)):
        img = make_floor(size=size)
        assert model.score(img).shape == size


def test_segment_returns_bool(model):
    train(model, frames=5)
    assert model.segment(make_floor()).dtype == bool


def test_draw_sample_region_does_not_mutate_input(model):
    img = make_floor()
    before = img.copy()
    model.draw_sample_region(img)
    np.testing.assert_array_equal(img, before)
