"""
Traversability costmap.

A metric grid in the robot's frame where each cell carries a cost from 0
(known-good floor) to 100 (do not enter). This is where the open-set idea
becomes actionable: rather than a boolean hazard flag, every patch of ground
gets a graded cost, and the planner weighs a detour against the risk.

Three distinct states matter, and conflating them is how robots get into
trouble:

* **Free** - seen, and it looks like floor already proven safe.
* **Lethal** - seen, and something ends the floor there. It does not matter
  what: a wall, a step down, a cable, a spill.
* **Unknown** - not seen at all, or seen and not recognised. Occluded ground,
  everything past the first obstruction, and anything the floor model cannot
  vouch for. Costly by default, because assuming unseen ground is safe is
  exactly the failure this project exists to avoid.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .ground_projection import FreeSpaceBoundary


# Cost levels. Ordinary cells interpolate between FREE and LETHAL.
COST_FREE = 0
COST_LETHAL = 100


@dataclass
class CostmapConfig:
    """Extent and resolution of the grid, and how costs are assigned."""

    # Ground covered, in metres, in the robot frame (X right, Y forward).
    x_min: float = -1.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 2.5

    # Metres per cell. 5 cm is a sensible compromise for an indoor robot:
    # fine enough to find a gap, coarse enough to plan over quickly.
    resolution: float = 0.05

    # Cost for ground that has not been observed or cannot be vouched for.
    # High but not lethal, so the planner prefers known-good routes yet can
    # still choose to explore when there is no alternative.
    cost_unknown: int = 80

    # Robot footprint radius, metres. Lethal cells are inflated by this so the
    # planner can treat the robot as a point.
    robot_radius: float = 0.09

    # Extra soft margin beyond the footprint, discouraging wall-hugging.
    inflation_radius: float = 0.12


class Costmap:
    """
    A traversability grid in the robot frame.

    Cell (row 0) is the far edge and the last row is nearest the robot, so the
    rendered image reads like a top-down view.

    Args:
        config: Grid extent, resolution and cost policy.
    """

    def __init__(self, config: Optional[CostmapConfig] = None):
        self.config = config or CostmapConfig()
        c = self.config

        self.width = max(1, int(round((c.x_max - c.x_min) / c.resolution)))
        self.height = max(1, int(round((c.y_max - c.y_min) / c.resolution)))

        # Start fully unknown: nothing is safe until something says so.
        self.grid = np.full((self.height, self.width), c.cost_unknown, np.uint8)

    # ------------------------------------------------------------------
    # Coordinate conversion
    # ------------------------------------------------------------------

    def world_to_cell(self, x, y) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert world metres to (col, row) cell indices.

        Indices may fall outside the grid; callers should check with
        `in_bounds` before indexing.
        """
        c = self.config
        col = (np.asarray(x, float) - c.x_min) / c.resolution
        # Far ground at the top of the image, near ground at the bottom
        row = (c.y_max - np.asarray(y, float)) / c.resolution
        return np.floor(col).astype(int), np.floor(row).astype(int)

    def cell_to_world(self, col, row) -> Tuple[np.ndarray, np.ndarray]:
        """Convert (col, row) cell indices to the world metres at cell centre."""
        c = self.config
        x = c.x_min + (np.asarray(col, float) + 0.5) * c.resolution
        y = c.y_max - (np.asarray(row, float) + 0.5) * c.resolution
        return x, y

    def in_bounds(self, col, row) -> np.ndarray:
        """Whether cell indices fall inside the grid."""
        col = np.asarray(col)
        row = np.asarray(row)
        return (col >= 0) & (col < self.width) & (row >= 0) & (row < self.height)

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Reset every cell to unknown."""
        self.grid[:] = self.config.cost_unknown

    def add_free_space(self, boundary: FreeSpaceBoundary) -> None:
        """
        Mark the visible floor as free and its far edge as lethal.

        The free region is the fan between the robot and the traced floor
        boundary. Everything beyond that edge stays unknown, because the
        obstruction hides it - which is exactly right: the robot genuinely
        cannot see what is behind a wall or over a step.
        """
        usable = boundary.valid
        if not np.any(usable):
            return

        xs = boundary.x[usable]
        ys = boundary.y[usable]

        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]

        # Polygon: along the boundary, then back along the robot's near edge.
        poly_x = np.concatenate([xs, [xs[-1], xs[0]]])
        poly_y = np.concatenate([ys, [self.config.y_min, self.config.y_min]])

        col, row = self.world_to_cell(poly_x, poly_y)
        pts = np.stack([col, row], axis=1).astype(np.int32)

        free_layer = np.zeros_like(self.grid)
        cv2.fillPoly(free_layer, [pts], 1)
        self.grid[free_layer.astype(bool)] = COST_FREE

        # The boundary itself is where the floor stopped: block it.
        blocked = usable & ~boundary.reached_horizon
        if np.any(blocked):
            bcol, brow = self.world_to_cell(boundary.x[blocked], boundary.y[blocked])
            ok = self.in_bounds(bcol, brow)
            self.grid[brow[ok], bcol[ok]] = COST_LETHAL

    def add_obstacle_point(self, x: float, y: float, radius: float = 0.0) -> None:
        """Mark a circular region around a world point as lethal."""
        col, row = self.world_to_cell(x, y)
        r_cells = max(1, int(round(radius / self.config.resolution)))
        cv2.circle(self.grid, (int(col), int(row)), r_cells, COST_LETHAL, -1)

    def add_obstacles(
        self,
        points: Sequence[Tuple[float, float]],
        radius: float = 0.05,
    ) -> None:
        """Mark several world points as lethal, e.g. from object detections."""
        for x, y in points:
            self.add_obstacle_point(x, y, radius)

    def mark_unknown_beyond(self, boundary: FreeSpaceBoundary) -> None:
        """
        Force everything past the floor boundary back to unknown.

        Useful after adding obstacles, to make sure nothing has optimistically
        marked occluded ground as free.
        """
        usable = boundary.valid
        if not np.any(usable):
            return

        for x, y in zip(boundary.x[usable], boundary.y[usable]):
            col, row = self.world_to_cell(x, y)
            if 0 <= col < self.width:
                top = max(0, int(row))
                self.grid[:top, int(col)] = np.maximum(
                    self.grid[:top, int(col)], self.config.cost_unknown
                )

    # ------------------------------------------------------------------
    # Inflation
    # ------------------------------------------------------------------

    def inflate(self) -> None:
        """
        Grow lethal regions by the robot footprint, then add a soft gradient.

        After this the planner can treat the robot as a single point, which is
        what makes the search tractable. The gradient beyond the hard radius
        biases routes away from grazing obstacles without forbidding it.
        """
        c = self.config
        lethal = (self.grid >= COST_LETHAL).astype(np.uint8)
        if not lethal.any():
            return

        # Distance in cells from the nearest lethal cell
        distance = cv2.distanceTransform(1 - lethal, cv2.DIST_L2, 3)
        distance_m = distance * c.resolution

        # Anything the robot's body would touch is itself lethal
        hard = distance_m <= c.robot_radius
        self.grid[hard] = COST_LETHAL

        # Soft falloff out to the inflation radius
        if c.inflation_radius > c.robot_radius:
            band = (distance_m > c.robot_radius) & (distance_m <= c.inflation_radius)
            if np.any(band):
                span = c.inflation_radius - c.robot_radius
                ratio = (distance_m[band] - c.robot_radius) / span
                soft = ((1.0 - ratio) * (COST_LETHAL - 1)).astype(np.uint8)
                self.grid[band] = np.maximum(self.grid[band], soft)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def cost_at(self, x: float, y: float) -> int:
        """Cost at a world point, or lethal if it falls outside the grid."""
        col, row = self.world_to_cell(x, y)
        if not bool(self.in_bounds(col, row)):
            return COST_LETHAL
        return int(self.grid[int(row), int(col)])

    def is_traversable(self, x: float, y: float, max_cost: int = 99) -> bool:
        """Whether a world point is safe enough to drive through."""
        return self.cost_at(x, y) <= max_cost

    def forward_clearance(
        self,
        corridor_half_width: float = 0.10,
        max_cost: int = 50,
    ) -> float:
        """
        Distance the robot can drive straight ahead before hitting cost.

        The most basic safety question there is, and the one that decides
        stop-or-go when no planner is running.

        Args:
            corridor_half_width: Half the width of the corridor checked, which
                should be at least the robot's half-width.
            max_cost: Cost above which the corridor counts as obstructed. The
                default sits below `cost_unknown`, so unseen ground does not
                read as clear - reporting a clear path through ground that was
                never observed is the failure this whole package exists to
                prevent.
        """
        c = self.config
        steps = int((c.y_max - c.y_min) / c.resolution)
        xs = np.arange(-corridor_half_width, corridor_half_width + 1e-9, c.resolution)

        # Step along cell centres. y_min is the outer edge of the nearest row,
        # which maps to a row index one past the end of the grid.
        for i in range(steps):
            y = c.y_min + (i + 0.5) * c.resolution
            if any(self.cost_at(x, y) > max_cost for x in xs):
                return max(0.0, y - c.y_min)

        return c.y_max - c.y_min

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self, scale: int = 3) -> np.ndarray:
        """
        Colour visualisation: green free, red lethal, grey unknown.

        Args:
            scale: Pixels per cell.

        Returns:
            BGR image.
        """
        h, w = self.grid.shape
        img = np.zeros((h, w, 3), np.uint8)

        unknown = self.grid == self.config.cost_unknown
        lethal = self.grid >= COST_LETHAL
        free = self.grid == COST_FREE
        graded = ~(unknown | lethal | free)

        img[free] = (60, 180, 60)
        img[unknown] = (70, 70, 70)
        img[lethal] = (40, 40, 220)

        if np.any(graded):
            ratio = self.grid[graded].astype(np.float32) / COST_LETHAL
            img[graded] = np.stack([
                (60 * (1 - ratio)).astype(np.uint8),
                (180 * (1 - ratio) + 80 * ratio).astype(np.uint8),
                (60 * (1 - ratio) + 220 * ratio).astype(np.uint8),
            ], axis=1)

        img = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

        # Robot marker at its own origin
        col, row = self.world_to_cell(0.0, self.config.y_min)
        cv2.circle(img, (int(col) * scale, min(int(row) * scale, img.shape[0] - 1)),
                   max(2, scale), (255, 255, 255), -1)

        return img
