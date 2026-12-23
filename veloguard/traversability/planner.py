"""
Planning over the traversability costmap.

Two levels, because a robot needs both:

* `choose_heading` - a reactive local planner. Fans out candidate arcs a
  differential-drive robot can actually follow, scores each against the
  costmap, and returns the best. Cheap enough to run every frame, and it never
  needs a goal, so it works as a wandering "drive safely" behaviour.
* `plan_path` - an A* search for when there *is* a goal and a detour is needed,
  such as routing around a spill rather than stopping at it.

Both read cost rather than a boolean, so "go around" and "stop" fall out of the
same mechanism: a route exists if its accumulated cost is acceptable.
"""

import heapq
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .costmap import COST_LETHAL, Costmap


@dataclass
class HeadingChoice:
    """Result of the reactive planner."""

    steer: float              # -1 hard left .. 0 straight .. +1 hard right
    clearance_m: float        # how far the chosen arc runs before cost
    cost: float               # accumulated cost along the chosen arc
    safe: bool                # whether anything acceptable was found
    reason: str               # human-readable, for logs and on-screen text

    @property
    def should_stop(self) -> bool:
        return not self.safe


def _arc_points(
    steer: float,
    length_m: float,
    step_m: float = 0.05,
) -> List[Tuple[float, float]]:
    """
    Sample points along an arc a differential-drive robot can follow.

    steer=0 is straight ahead; larger magnitudes curve harder. Modelled as a
    constant-curvature arc, which is what a two-wheeled robot drives when the
    wheel speeds are held fixed.
    """
    points: List[Tuple[float, float]] = []
    n = max(1, int(length_m / step_m))

    # Curvature in 1/m. The cap sets the tightest turn considered.
    max_curvature = 4.0
    k = steer * max_curvature

    for i in range(1, n + 1):
        s = i * step_m
        if abs(k) < 1e-6:
            points.append((0.0, s))
        else:
            r = 1.0 / k
            theta = s * k
            points.append((r * (1 - math.cos(theta)), r * math.sin(theta)))

    return points


def choose_heading(
    costmap: Costmap,
    num_candidates: int = 21,
    lookahead_m: float = 0.8,
    min_clearance_m: float = 0.25,
    straight_bias: float = 0.35,
    max_traversable_cost: int = 50,
) -> HeadingChoice:
    """
    Pick the best arc to drive, or report that none is safe.

    Args:
        costmap: The traversability grid, already inflated.
        num_candidates: How many steering angles to try across the range.
        lookahead_m: How far along each arc to evaluate.
        min_clearance_m: An arc must stay clear at least this far to count as
            safe. Below this the robot should stop rather than creep forward.
        straight_bias: Penalty weight on turning, so the robot does not weave
            when several arcs are equally clear.
        max_traversable_cost: Cost above which an arc is treated as blocked.
            The default sits below `CostmapConfig.cost_unknown`, so the
            reactive planner refuses to drive into ground it has not seen.
            Unknown is not free - that is the whole point of the design.

    Returns:
        HeadingChoice. Check `should_stop` before driving.
    """
    best: Optional[HeadingChoice] = None
    blocking_cost = min(max_traversable_cost + 1, COST_LETHAL)

    for steer in np.linspace(-1.0, 1.0, num_candidates):
        total_cost = 0.0
        clearance = 0.0
        blocked = False

        for x, y in _arc_points(float(steer), lookahead_m):
            cost = costmap.cost_at(x, y)
            if cost >= blocking_cost:
                blocked = True
                break
            total_cost += cost
            clearance = math.hypot(x, y)

        # Prefer arcs that stay clear furthest, then cheapest, then straightest
        score = (
            -clearance * 100.0
            + total_cost * 0.1
            + abs(float(steer)) * straight_bias * 100.0
        )

        candidate = HeadingChoice(
            steer=float(steer),
            clearance_m=clearance,
            cost=total_cost,
            safe=clearance >= min_clearance_m,
            reason="blocked" if blocked else "clear",
        )
        candidate_score = score

        if best is None or candidate_score < getattr(best, "_score", math.inf):
            candidate._score = candidate_score  # type: ignore[attr-defined]
            best = candidate

    if best is None:
        return HeadingChoice(0.0, 0.0, 0.0, False, "no candidates evaluated")

    if not best.safe:
        best.reason = (
            f"no arc clears {min_clearance_m:.2f} m "
            f"(best {best.clearance_m:.2f} m) - stopping"
        )
    elif abs(best.steer) < 0.05:
        best.reason = f"clear ahead for {best.clearance_m:.2f} m"
    else:
        side = "left" if best.steer < 0 else "right"
        best.reason = f"steering {side}, {best.clearance_m:.2f} m clear"

    return best


def plan_path(
    costmap: Costmap,
    goal_xy: Tuple[float, float],
    start_xy: Optional[Tuple[float, float]] = None,
    max_cost: int = 99,
) -> Optional[List[Tuple[float, float]]]:
    """
    A* over the costmap from start to goal.

    Cell cost is added to the step cost, so the search naturally prefers
    known-good floor and will detour around expensive-but-passable ground
    rather than treating every hazard as a wall.

    Args:
        costmap: Inflated traversability grid.
        goal_xy: Target in world metres.
        start_xy: Start in world metres. Defaults to the cell nearest the
            robot; `y_min` itself is the outer edge of that cell and maps one
            row past the end of the grid.
        max_cost: Cells above this are impassable.

    Returns:
        List of (x, y) world waypoints, or None if no route exists.
    """
    if start_xy is None:
        start_xy = (0.0, costmap.config.y_min + costmap.config.resolution * 0.5)

    start_col, start_row = costmap.world_to_cell(*start_xy)
    goal_col, goal_row = costmap.world_to_cell(*goal_xy)

    # Snap a start sitting exactly on the grid edge back into the grid.
    start_row = int(np.clip(start_row, 0, costmap.height - 1))
    start_col = int(np.clip(start_col, 0, costmap.width - 1))

    start = (start_row, start_col)
    goal = (int(goal_row), int(goal_col))

    if not bool(costmap.in_bounds(goal[1], goal[0])):
        return None

    if costmap.grid[goal] > max_cost:
        return None

    h, w = costmap.grid.shape

    def heuristic(cell):
        return math.hypot(cell[0] - goal[0], cell[1] - goal[1])

    neighbours = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
    ]

    open_set = [(heuristic(start), 0.0, start)]
    came_from = {}
    g_score = {start: 0.0}
    closed = set()

    while open_set:
        _, g, current = heapq.heappop(open_set)

        if current == goal:
            path = [current]
            while path[-1] in came_from:
                path.append(came_from[path[-1]])
            path.reverse()
            return [
                (float(x), float(y))
                for x, y in (costmap.cell_to_world(c, r) for r, c in path)
            ]

        if current in closed:
            continue
        closed.add(current)

        for dr, dc in neighbours:
            nr, nc = current[0] + dr, current[1] + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue

            cell_cost = int(costmap.grid[nr, nc])
            if cell_cost > max_cost:
                continue

            step = math.hypot(dr, dc)
            tentative = g + step + cell_cost * 0.05

            if tentative < g_score.get((nr, nc), math.inf):
                g_score[(nr, nc)] = tentative
                came_from[(nr, nc)] = current
                heapq.heappush(open_set, (tentative + heuristic((nr, nc)), tentative, (nr, nc)))

    return None
