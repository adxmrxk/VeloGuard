"""
Tests for the traversability costmap and the planners that read it.

The behaviour that matters most here is the conservative default: unseen ground
must never be mistaken for safe ground, and a blocked path must produce a stop
rather than an optimistic guess.
"""

import numpy as np
import pytest

from veloguard.traversability.costmap import (
    COST_FREE,
    COST_LETHAL,
    Costmap,
    CostmapConfig,
)
from veloguard.traversability.ground_projection import FreeSpaceBoundary
from veloguard.traversability.planner import choose_heading, plan_path


@pytest.fixture
def config():
    return CostmapConfig(
        x_min=-1.0, x_max=1.0, y_min=0.0, y_max=2.0,
        resolution=0.05, robot_radius=0.08, inflation_radius=0.10,
    )


@pytest.fixture
def costmap(config):
    return Costmap(config)


def boundary_at(distance_m, x_span=(-0.9, 0.9), n=40, blocked=True):
    """A flat floor boundary at a constant distance across the view."""
    xs = np.linspace(*x_span, n)
    ys = np.full(n, float(distance_m))
    return FreeSpaceBoundary(
        columns=np.arange(n),
        rows=np.zeros(n),
        x=xs,
        y=ys,
        valid=np.ones(n, bool),
        reached_horizon=np.zeros(n, bool) if blocked else np.ones(n, bool),
    )


# ----------------------------------------------------------------------
# Grid basics
# ----------------------------------------------------------------------

def test_grid_dimensions_follow_config(config):
    cm = Costmap(config)
    assert cm.width == 40   # 2.0 m / 0.05
    assert cm.height == 40  # 2.0 m / 0.05


def test_starts_entirely_unknown(costmap, config):
    """Nothing is safe until something observes it."""
    assert np.all(costmap.grid == config.cost_unknown)
    assert not costmap.is_traversable(0.0, 1.0, max_cost=50)


def test_world_cell_roundtrip(costmap):
    for x, y in [(0.0, 0.5), (-0.5, 1.5), (0.7, 0.2)]:
        col, row = costmap.world_to_cell(x, y)
        x2, y2 = costmap.cell_to_world(col, row)
        assert abs(float(x2) - x) <= costmap.config.resolution
        assert abs(float(y2) - y) <= costmap.config.resolution


def test_far_ground_is_at_the_top(costmap):
    """Row 0 must be the far edge, so render() reads as a top-down view."""
    _, near_row = costmap.world_to_cell(0.0, 0.1)
    _, far_row = costmap.world_to_cell(0.0, 1.9)
    assert far_row < near_row


def test_outside_grid_is_lethal(costmap):
    assert costmap.cost_at(5.0, 5.0) == COST_LETHAL
    assert not costmap.is_traversable(5.0, 5.0)


# ----------------------------------------------------------------------
# Free space
# ----------------------------------------------------------------------

def test_free_space_marks_near_ground_free(costmap):
    costmap.add_free_space(boundary_at(1.0))
    assert costmap.cost_at(0.0, 0.5) == COST_FREE


def test_ground_beyond_boundary_stays_unknown(costmap, config):
    """
    An obstruction hides what is behind it. That ground must stay unknown,
    never become free - this is the core safety property.
    """
    costmap.add_free_space(boundary_at(1.0))
    assert costmap.cost_at(0.0, 1.6) == config.cost_unknown


def test_boundary_itself_is_lethal(costmap):
    costmap.add_free_space(boundary_at(1.0))
    costs = [costmap.cost_at(x, 1.0) for x in (-0.4, 0.0, 0.4)]
    assert all(c >= COST_LETHAL for c in costs)


def test_unobstructed_view_leaves_no_lethal_edge(costmap):
    """If the floor ran to the horizon, nothing blocked it."""
    costmap.add_free_space(boundary_at(1.8, blocked=False))
    assert costmap.cost_at(0.0, 0.9) == COST_FREE
    assert costmap.cost_at(0.0, 1.8) < COST_LETHAL


def test_empty_boundary_is_a_no_op(costmap, config):
    empty = FreeSpaceBoundary(
        columns=np.array([]), rows=np.array([]), x=np.array([]),
        y=np.array([]), valid=np.array([], bool),
        reached_horizon=np.array([], bool),
    )
    costmap.add_free_space(empty)
    assert np.all(costmap.grid == config.cost_unknown)


# ----------------------------------------------------------------------
# Obstacles and inflation
# ----------------------------------------------------------------------

def test_obstacle_point_is_lethal(costmap):
    costmap.add_free_space(boundary_at(1.8, blocked=False))
    costmap.add_obstacle_point(0.3, 0.8, radius=0.05)
    assert costmap.cost_at(0.3, 0.8) == COST_LETHAL


def test_inflation_blocks_cells_within_robot_radius(costmap, config):
    costmap.add_free_space(boundary_at(1.8, blocked=False))
    costmap.add_obstacle_point(0.0, 1.0, radius=0.02)
    costmap.inflate()

    # A point closer than the robot radius must now be lethal too
    assert costmap.cost_at(config.robot_radius * 0.5, 1.0) == COST_LETHAL


def test_inflation_leaves_distant_floor_free(costmap):
    costmap.add_free_space(boundary_at(1.8, blocked=False))
    costmap.add_obstacle_point(0.8, 1.5, radius=0.02)
    costmap.inflate()

    assert costmap.cost_at(-0.8, 0.3) == COST_FREE


def test_inflation_creates_a_cost_gradient(costmap):
    """Cost should fall off with distance, not jump straight to free."""
    costmap.add_free_space(boundary_at(1.8, blocked=False))
    costmap.add_obstacle_point(0.0, 1.0, radius=0.02)
    costmap.inflate()

    near = costmap.cost_at(0.09, 1.0)
    far = costmap.cost_at(0.30, 1.0)
    assert near > far


def test_inflate_without_obstacles_is_harmless(costmap):
    costmap.add_free_space(boundary_at(1.8, blocked=False))
    costmap.inflate()
    assert costmap.cost_at(0.0, 0.5) == COST_FREE


# ----------------------------------------------------------------------
# Forward clearance
# ----------------------------------------------------------------------

def test_forward_clearance_matches_obstacle_distance(costmap):
    costmap.add_free_space(boundary_at(1.0))
    clearance = costmap.forward_clearance()
    assert clearance == pytest.approx(1.0, abs=0.15)


def test_clearance_shrinks_as_obstacle_approaches(costmap, config):
    def clearance_for(d):
        cm = Costmap(config)
        cm.add_free_space(boundary_at(d))
        return cm.forward_clearance()

    assert clearance_for(0.5) < clearance_for(1.2)


# ----------------------------------------------------------------------
# Reactive planner
# ----------------------------------------------------------------------

def test_open_floor_drives_straight(costmap):
    costmap.add_free_space(boundary_at(1.9, blocked=False))
    costmap.inflate()

    choice = choose_heading(costmap)
    assert choice.safe
    assert abs(choice.steer) < 0.15, "clear floor should not provoke a turn"


def test_wall_ahead_triggers_a_stop(costmap):
    """Floor ending right in front must stop the robot, not slow it."""
    costmap.add_free_space(boundary_at(0.15))
    costmap.inflate()

    choice = choose_heading(costmap, min_clearance_m=0.25)
    assert choice.should_stop
    assert "stopping" in choice.reason


def test_clear_path_ahead_is_not_disturbed_by_a_side_hazard(costmap):
    """
    A hazard off to the side that does not block the path should not provoke
    a turn. Swerving at things that were never in the way is its own failure.
    """
    costmap.add_free_space(boundary_at(1.9, blocked=False))
    for y in np.arange(0.3, 1.2, 0.05):
        costmap.add_obstacle_point(0.55, float(y), radius=0.05)
    costmap.inflate()

    choice = choose_heading(costmap)
    assert choice.safe
    assert abs(choice.steer) < 0.2


def test_hazard_blocking_the_path_steers_into_the_gap(costmap):
    """
    A barrier covering the centre and the right, with a gap on the left, must
    produce a left turn - "go around" rather than "stop".
    """
    costmap.add_free_space(boundary_at(1.9, blocked=False))
    for x in np.arange(-0.15, 0.95, 0.05):
        costmap.add_obstacle_point(float(x), 0.55, radius=0.05)
    costmap.inflate()

    choice = choose_heading(costmap)
    assert choice.safe, "a gap exists on the left, so it should not stop"
    assert choice.steer < 0, "should steer left into the gap"


def test_fully_unknown_map_refuses_to_drive(costmap):
    """
    With nothing observed, the robot must not move. Unknown is not free.
    """
    choice = choose_heading(costmap)
    assert choice.should_stop


def test_heading_reason_is_populated(costmap):
    costmap.add_free_space(boundary_at(1.9, blocked=False))
    costmap.inflate()
    assert choose_heading(costmap).reason


# ----------------------------------------------------------------------
# A* planning
# ----------------------------------------------------------------------

def test_path_found_across_open_floor(costmap):
    costmap.add_free_space(boundary_at(1.9, blocked=False))
    costmap.inflate()

    path = plan_path(costmap, goal_xy=(0.0, 1.5))
    assert path is not None
    assert len(path) > 2
    assert path[-1][1] == pytest.approx(1.5, abs=0.1)


def test_path_routes_around_a_hazard(costmap):
    """
    A partial barrier should be driven around, not through - this is the
    "go around the spill" behaviour rather than "stop at the spill".
    """
    costmap.add_free_space(boundary_at(1.9, blocked=False))
    for x in np.arange(-0.9, 0.35, 0.05):
        costmap.add_obstacle_point(float(x), 1.0, radius=0.04)
    costmap.inflate()

    path = plan_path(costmap, goal_xy=(0.0, 1.6))
    assert path is not None, "a gap on the right exists and should be used"

    # Every waypoint must avoid the barrier itself
    assert all(costmap.cost_at(x, y) < COST_LETHAL for x, y in path)

    # The detour has to pass through the gap on the right
    near_barrier = [x for x, y in path if 0.95 <= y <= 1.05]
    assert near_barrier and max(near_barrier) > 0.3


def test_no_path_through_a_full_barrier(costmap):
    """A wall spanning the map must produce no route, not a route through it."""
    costmap.add_free_space(boundary_at(1.9, blocked=False))
    for x in np.arange(-1.0, 1.0, 0.04):
        costmap.add_obstacle_point(float(x), 1.0, radius=0.05)
    costmap.inflate()

    assert plan_path(costmap, goal_xy=(0.0, 1.7)) is None


def test_goal_outside_the_map_returns_none(costmap):
    costmap.add_free_space(boundary_at(1.9, blocked=False))
    assert plan_path(costmap, goal_xy=(9.0, 9.0)) is None


def test_goal_on_a_hazard_returns_none(costmap):
    costmap.add_free_space(boundary_at(1.9, blocked=False))
    costmap.add_obstacle_point(0.0, 1.2, radius=0.1)
    costmap.inflate()

    assert plan_path(costmap, goal_xy=(0.0, 1.2)) is None


# ----------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------

def test_render_produces_a_bgr_image(costmap):
    costmap.add_free_space(boundary_at(1.0))
    costmap.inflate()

    img = costmap.render(scale=3)
    assert img.ndim == 3 and img.shape[2] == 3
    assert img.shape[0] == costmap.height * 3
    assert img.dtype == np.uint8
