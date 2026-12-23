"""
Tests for camera calibration and ground-plane projection.

The geometry here is load-bearing: every distance, costmap cell and planning
decision downstream inherits its errors. These tests pin it against closed-form
answers rather than against whatever the code happened to produce.
"""

import numpy as np
import pytest

from veloguard.traversability.calibration import (
    CameraCalibration,
    ChessboardCalibrator,
)
from veloguard.traversability.ground_projection import (
    GroundPlane,
    extract_free_space,
)


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

@pytest.fixture
def level_camera():
    """A level camera 0.5 m up, 640x480, principal point centred."""
    return CameraCalibration(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0,
        image_width=640, image_height=480,
        height_m=0.5, pitch_deg=0.0,
    )


@pytest.fixture
def tilted_camera():
    """Same camera tilted 20 degrees down, as a robot camera would be."""
    return CameraCalibration(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0,
        image_width=640, image_height=480,
        height_m=0.5, pitch_deg=20.0,
    )


# ----------------------------------------------------------------------
# Closed-form checks
# ----------------------------------------------------------------------

def test_level_camera_distance_matches_closed_form(level_camera):
    """
    For a level camera the pinhole relation is exact:
        y = fy * h / (v - cy)
    """
    g = GroundPlane(level_camera)

    for v_offset in (10.0, 50.0, 100.0, 200.0):
        v = level_camera.cy + v_offset
        expected = level_camera.fy * level_camera.height_m / v_offset

        x, y, valid = g.pixel_to_ground(np.array(level_camera.cx), np.array(v))

        assert bool(valid)
        assert x == pytest.approx(0.0, abs=1e-9), "centre column must be x=0"
        assert float(y) == pytest.approx(expected, rel=1e-9)


def test_horizon_is_principal_row_when_level(level_camera):
    """With no tilt the horizon sits exactly on the principal point row."""
    g = GroundPlane(level_camera)
    assert g.horizon_v() == pytest.approx(level_camera.cy, abs=1e-9)


def test_pixels_above_horizon_are_invalid(level_camera):
    """Rays at or above the horizon never reach the floor."""
    g = GroundPlane(level_camera)

    for v in (0.0, 100.0, level_camera.cy - 1.0, level_camera.cy):
        _, _, valid = g.pixel_to_ground(np.array(320.0), np.array(v))
        assert not bool(valid), f"row {v} should not project to the floor"


def test_tilting_down_lifts_the_horizon(tilted_camera, level_camera):
    """Pitching the camera down moves the horizon up the image (smaller v)."""
    assert GroundPlane(tilted_camera).horizon_v() < GroundPlane(level_camera).horizon_v()


def test_further_ground_appears_higher_in_image(tilted_camera):
    """Distance and image row must be monotonically related."""
    g = GroundPlane(tilted_camera)
    rows = [g.row_for_distance(d) for d in (0.3, 0.6, 1.0, 2.0, 4.0)]

    assert all(r is not None for r in rows)
    assert rows == sorted(rows, reverse=True), "further away must mean higher up"


# ----------------------------------------------------------------------
# Round trips
# ----------------------------------------------------------------------

@pytest.mark.parametrize("pitch", [0.0, 10.0, 25.0, 45.0])
def test_pixel_ground_roundtrip(pitch):
    """pixel -> ground -> pixel must return the original pixel."""
    calib = CameraCalibration(
        fx=480.0, fy=475.0, cx=310.0, cy=250.0,
        image_width=640, image_height=480,
        height_m=0.35, pitch_deg=pitch,
    )
    g = GroundPlane(calib)

    us = np.array([50.0, 200.0, 320.0, 500.0, 600.0])
    vs = np.full_like(us, 400.0)

    x, y, valid = g.pixel_to_ground(us, vs)
    assert np.all(valid)

    u2, v2, valid2 = g.ground_to_pixel(x, y)
    assert np.all(valid2)
    np.testing.assert_allclose(u2, us, rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(v2, vs, rtol=1e-8, atol=1e-7)


def test_ground_pixel_roundtrip(tilted_camera):
    """ground -> pixel -> ground must return the original floor point."""
    g = GroundPlane(tilted_camera)

    xs = np.array([-0.8, -0.2, 0.0, 0.3, 0.9])
    ys = np.array([0.4, 0.7, 1.0, 1.5, 2.5])

    u, v, valid = g.ground_to_pixel(xs, ys)
    assert np.all(valid)

    x2, y2, valid2 = g.pixel_to_ground(u, v)
    assert np.all(valid2)
    np.testing.assert_allclose(x2, xs, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(y2, ys, rtol=1e-8, atol=1e-8)


def test_symmetry_about_centre_column(tilted_camera):
    """Mirrored columns must give mirrored X at identical distance."""
    g = GroundPlane(tilted_camera)
    cx = tilted_camera.cx

    xl, yl, _ = g.pixel_to_ground(np.array(cx - 120.0), np.array(400.0))
    xr, yr, _ = g.pixel_to_ground(np.array(cx + 120.0), np.array(400.0))

    assert float(xl) == pytest.approx(-float(xr), rel=1e-9)
    assert float(yl) == pytest.approx(float(yr), rel=1e-9)


# ----------------------------------------------------------------------
# Calibration plumbing
# ----------------------------------------------------------------------

def test_calibration_save_load_roundtrip(tmp_path, tilted_camera):
    path = tilted_camera.save(tmp_path / "calib.yaml")
    loaded = CameraCalibration.load(path)

    assert loaded.fx == tilted_camera.fx
    assert loaded.cx == tilted_camera.cx
    assert loaded.height_m == tilted_camera.height_m
    assert loaded.pitch_deg == tilted_camera.pitch_deg
    assert loaded.dist_coeffs == tilted_camera.dist_coeffs


def test_scaling_preserves_geometry(tilted_camera):
    """
    Halving the resolution must not change where a floor point lands in
    normalised terms - the same world point should map to the same relative
    position in the smaller image.
    """
    full = GroundPlane(tilted_camera)
    half = GroundPlane(tilted_camera, image_size=(320, 240))

    u_full, v_full, _ = full.ground_to_pixel(np.array(0.3), np.array(1.2))
    u_half, v_half, _ = half.ground_to_pixel(np.array(0.3), np.array(1.2))

    assert float(u_half) == pytest.approx(float(u_full) / 2.0, rel=1e-9)
    assert float(v_half) == pytest.approx(float(v_full) / 2.0, rel=1e-9)


def test_scaled_to_is_identity_at_same_size(tilted_camera):
    assert tilted_camera.scaled_to(640, 480) is tilted_camera


def test_from_fov_produces_sane_focal_length():
    """A 90 degree horizontal FOV puts fx at half the image width."""
    calib = CameraCalibration.from_fov(640, 480, horizontal_fov_deg=90.0)
    assert calib.fx == pytest.approx(320.0, rel=1e-9)
    assert calib.cx == 320.0


def test_calibrator_rejects_too_few_views():
    with pytest.raises(ValueError, match="at least 3"):
        ChessboardCalibrator().calibrate()


def test_chessboard_calibration_recovers_known_intrinsics():
    """
    Render a synthetic chessboard from known intrinsics, then check the
    calibrator solves back to roughly those values. This exercises the real
    OpenCV path rather than mocking it away.
    """
    import cv2

    true_fx, true_fy, true_cx, true_cy = 600.0, 600.0, 320.0, 240.0
    K = np.array([[true_fx, 0, true_cx], [0, true_fy, true_cy], [0, 0, 1]], float)
    pattern, square = (9, 6), 0.025

    grid = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    grid *= square

    # A 9x6 interior-corner board is physically 10x7 squares, so the square
    # lattice runs one step beyond the corner grid on every side.
    nx, ny = pattern[0] + 2, pattern[1] + 2
    lattice = np.zeros((nx * ny, 3), np.float32)
    lattice[:, :2] = np.mgrid[-1:pattern[0] + 1, -1:pattern[1] + 1].T.reshape(-1, 2)
    lattice *= square

    calibrator = ChessboardCalibrator(pattern_size=pattern, square_size_m=square)

    # A spread of viewpoints; calibration is ill-conditioned from one angle.
    poses = [
        ((0.0, 0.0, 0.0), (-0.10, -0.07, 0.45)),
        ((0.25, 0.0, 0.0), (-0.10, -0.05, 0.50)),
        ((0.0, 0.25, 0.0), (-0.12, -0.07, 0.50)),
        ((-0.25, 0.0, 0.0), (-0.10, -0.09, 0.55)),
        ((0.0, -0.25, 0.0), (-0.08, -0.07, 0.55)),
        ((0.18, 0.18, 0.0), (-0.11, -0.06, 0.48)),
        ((-0.18, 0.18, 0.1), (-0.11, -0.08, 0.52)),
    ]

    for rvec, tvec in poses:
        pts, _ = cv2.projectPoints(
            lattice, np.array(rvec, float), np.array(tvec, float), K, None
        )
        img = np.full((480, 640), 255, np.uint8)

        # Fill alternating squares so findChessboardCorners has real structure
        pts2d = pts.reshape(ny, nx, 2)
        for r in range(ny - 1):
            for c in range(nx - 1):
                if (r + c) % 2 == 0:
                    quad = np.array([
                        pts2d[r, c], pts2d[r, c + 1],
                        pts2d[r + 1, c + 1], pts2d[r + 1, c],
                    ], np.int32)
                    cv2.fillConvexPoly(img, quad, 0)

        # A quiet border helps the detector find the board edge
        bordered = np.full((560, 720), 255, np.uint8)
        bordered[40:520, 40:680] = img
        calibrator.add_image(cv2.cvtColor(bordered, cv2.COLOR_GRAY2BGR))

    if calibrator.num_captured < 3:
        pytest.skip("synthetic board not detected reliably in this OpenCV build")

    result = calibrator.calibrate()

    # Synthetic corners are noise-free, so tolerance can be fairly tight.
    assert result.fx == pytest.approx(true_fx, rel=0.05)
    assert result.fy == pytest.approx(true_fy, rel=0.05)
    assert result.rms_reproj_error < 1.0


# ----------------------------------------------------------------------
# Free-space extraction
# ----------------------------------------------------------------------

def test_all_floor_reaches_horizon(tilted_camera):
    """An unobstructed floor must report no boundary in any column."""
    g = GroundPlane(tilted_camera)
    mask = np.ones((480, 640), bool)

    fs = extract_free_space(mask, g, column_step=16)

    assert fs.num_columns > 0
    assert np.all(fs.reached_horizon)
    assert fs.min_distance() is None


def test_obstacle_band_is_detected_at_expected_distance(tilted_camera):
    """
    Block out everything above a known image row and check the reported
    distance matches what the projection says that row means.
    """
    g = GroundPlane(tilted_camera)
    blocked_above = 400

    mask = np.ones((480, 640), bool)
    mask[:blocked_above, :] = False

    fs = extract_free_space(mask, g, column_step=16, min_run=3)

    assert not np.any(fs.reached_horizon)
    expected = g.distance_for_row(blocked_above - 1)
    assert fs.min_distance() == pytest.approx(expected, rel=0.05)


def test_nearer_obstacle_reports_shorter_distance(tilted_camera):
    """Moving an obstruction down the image must shorten the reported range."""
    g = GroundPlane(tilted_camera)

    def distance_when_blocked_above(row):
        mask = np.ones((480, 640), bool)
        mask[:row, :] = False
        return extract_free_space(mask, g, column_step=16).min_distance()

    near = distance_when_blocked_above(440)
    far = distance_when_blocked_above(330)

    assert near < far


def test_speckle_does_not_trigger_a_boundary(tilted_camera):
    """Isolated bad pixels must not be mistaken for an obstacle edge."""
    g = GroundPlane(tilted_camera)

    rng = np.random.default_rng(0)
    mask = np.ones((480, 640), bool)
    ys = rng.integers(300, 470, size=60)
    xs = rng.integers(0, 640, size=60)
    mask[ys, xs] = False  # single-pixel dropouts only

    fs = extract_free_space(mask, g, column_step=16, min_run=4)

    assert np.all(fs.reached_horizon), "min_run should reject single-pixel noise"


def test_boundary_points_are_ordered_left_to_right(tilted_camera):
    """Sanity check on the X ordering of the projected boundary."""
    g = GroundPlane(tilted_camera)
    mask = np.ones((480, 640), bool)
    mask[:420, :] = False

    fs = extract_free_space(mask, g, column_step=32)
    xs = fs.x[fs.valid]

    assert len(xs) > 2
    assert np.all(np.diff(xs) > 0)


# ----------------------------------------------------------------------
# Near-field visibility
# ----------------------------------------------------------------------

def test_min_distance_for_width_exceeds_nearest_visible(tilted_camera):
    """
    The camera's near field is a narrow wedge, so seeing a corridor of some
    width starts further out than seeing anything at all.
    """
    g = GroundPlane(tilted_camera)

    nearest_any = g.distance_for_row(tilted_camera.image_height - 1)
    nearest_wide = g.min_distance_for_width(0.15)

    assert nearest_wide is not None
    assert nearest_wide >= nearest_any


def test_wider_corridor_needs_more_distance(tilted_camera):
    """A wider corridor comes into view further away."""
    g = GroundPlane(tilted_camera)

    narrow = g.min_distance_for_width(0.05)
    wide = g.min_distance_for_width(0.40)

    assert narrow is not None and wide is not None
    assert wide >= narrow


def test_corridor_is_actually_visible_at_the_returned_distance(tilted_camera):
    """Both edges of the corridor must genuinely fall inside the image."""
    g = GroundPlane(tilted_camera)
    half_width = 0.20

    y = g.min_distance_for_width(half_width)
    assert y is not None

    u_left, _, ok_l = g.ground_to_pixel(np.array(-half_width), np.array(y))
    u_right, _, ok_r = g.ground_to_pixel(np.array(half_width), np.array(y))

    assert ok_l and ok_r
    assert 0 <= float(u_left) < tilted_camera.image_width
    assert 0 <= float(u_right) < tilted_camera.image_width
