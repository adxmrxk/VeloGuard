"""
The traversability pipeline: frame in, driving decision out.

Ties the stages together::

    frame
      -> floor model        which pixels look like proven-safe floor
      -> free space         where that floor stops, in metres
      -> costmap            a graded grid of where it is safe to drive
      -> planner            the best arc to follow
      -> safety supervisor  cross-checked against the physical sensors
      -> TraversabilityResult

Detections from the existing perception pipeline can be folded in as extra
obstacles, so object detection becomes one input among several rather than the
whole system.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .calibration import CameraCalibration
from .costmap import Costmap, CostmapConfig
from .floor_model import FloorModelConfig, SelfSupervisedFloorModel
from .fusion import ProximityReading, SafetyDecision, SafetySupervisor, Verdict
from .ground_projection import FreeSpaceBoundary, GroundPlane, extract_free_space
from .planner import HeadingChoice, choose_heading


@dataclass
class TraversabilityResult:
    """Everything the pipeline concluded about one frame."""

    frame_id: int
    floor_mask: np.ndarray
    boundary: FreeSpaceBoundary
    costmap: Costmap
    heading: HeadingChoice
    safety: SafetyDecision
    clearance_m: float
    model_ready: bool
    timing: Dict[str, float] = field(default_factory=dict)

    @property
    def may_drive(self) -> bool:
        return self.safety.may_drive

    def summary(self) -> str:
        """One-line status, suitable for a log or an overlay."""
        state = "LEARNING" if not self.model_ready else self.safety.verdict.name
        return (
            f"[{self.frame_id:05d}] {state:9s} "
            f"clear={self.clearance_m:4.2f}m "
            f"steer={self.heading.steer:+.2f} "
            f"| {self.safety.reason}"
        )


class TraversabilityPipeline:
    """
    Per-frame traversability estimation and driving decision.

    Args:
        calibration: Camera intrinsics and pose above the floor.
        costmap_config: Grid extent and cost policy.
        floor_config: Floor model tuning.
        image_size: (width, height) of incoming frames, if different from the
            calibration resolution.
    """

    def __init__(
        self,
        calibration: CameraCalibration,
        costmap_config: Optional[CostmapConfig] = None,
        floor_config: Optional[FloorModelConfig] = None,
        image_size: Optional[Tuple[int, int]] = None,
    ):
        self.calibration = calibration
        self.ground = GroundPlane(calibration, image_size=image_size)
        self.costmap_config = costmap_config or CostmapConfig()

        self.floor_model = SelfSupervisedFloorModel(self.ground, floor_config)
        self.supervisor = SafetySupervisor()

        self._frame_id = 0

    @property
    def model_ready(self) -> bool:
        return self.floor_model.is_ready

    def process_frame(
        self,
        frame: np.ndarray,
        reading: Optional[ProximityReading] = None,
        obstacles: Optional[Sequence[Tuple[float, float]]] = None,
        learn: bool = True,
    ) -> TraversabilityResult:
        """
        Run one frame through the whole stack.

        Args:
            frame: BGR image.
            reading: Physical sensor snapshot. Defaults to "all quiet", which
                is the right default for replaying recorded video with no
                sensor log alongside it.
            obstacles: Extra world-frame (x, y) points to mark lethal, for
                example object detections projected onto the ground.
            learn: Whether the floor model may learn from this frame. Set False
                when replaying footage that is not from the robot's own
                driving.

        Returns:
            TraversabilityResult.
        """
        self._frame_id += 1
        reading = reading or ProximityReading()
        timing: Dict[str, float] = {}

        # 1. Learn from the patch the robot just drove over, but only if the
        #    physical sensors agree that patch was actually safe.
        t0 = time.perf_counter()
        if learn:
            self.floor_model.update(
                frame,
                confirmed_safe=not (reading.cliff_detected or reading.wheel_slip),
            )
        timing["learn_ms"] = (time.perf_counter() - t0) * 1000

        # 2. Which pixels look like that floor?
        t0 = time.perf_counter()
        floor_mask = self.floor_model.segment(frame)
        timing["segment_ms"] = (time.perf_counter() - t0) * 1000

        # 3. Where does it stop, in metres?
        t0 = time.perf_counter()
        boundary = extract_free_space(floor_mask, self.ground)
        timing["boundary_ms"] = (time.perf_counter() - t0) * 1000

        # 4. Build the grid.
        t0 = time.perf_counter()
        costmap = Costmap(self.costmap_config)
        if self.model_ready:
            costmap.add_free_space(boundary)
        if obstacles:
            costmap.add_obstacles(obstacles, radius=0.06)
        costmap.inflate()
        timing["costmap_ms"] = (time.perf_counter() - t0) * 1000

        # 5. Choose an arc, then let the physical sensors veto it.
        #
        # The supervisor is asked about the clearance along the route actually
        # chosen, not about the straight-ahead corridor. Judging on straight
        # ahead alone would stop the robot at every hazard it could simply
        # drive around, which defeats the point of planning at all.
        t0 = time.perf_counter()
        straight_clearance = costmap.forward_clearance()
        heading = choose_heading(costmap)

        clearance = max(straight_clearance, heading.clearance_m) if heading.safe \
            else straight_clearance

        safety = self.supervisor.evaluate(
            vision_clearance_m=clearance,
            reading=reading,
            vision_ready=self.model_ready,
        )
        timing["decide_ms"] = (time.perf_counter() - t0) * 1000

        # A stop from the supervisor outranks whatever the planner wanted.
        if not safety.may_drive:
            heading = HeadingChoice(
                steer=0.0,
                clearance_m=clearance,
                cost=heading.cost,
                safe=False,
                reason=safety.reason,
            )

        timing["total_ms"] = sum(timing.values())

        return TraversabilityResult(
            frame_id=self._frame_id,
            floor_mask=floor_mask,
            boundary=boundary,
            costmap=costmap,
            heading=heading,
            safety=safety,
            clearance_m=clearance,
            model_ready=self.model_ready,
            timing=timing,
        )

    def reset(self) -> None:
        """Forget the learned floor. Use when the surface changes abruptly."""
        self.floor_model.reset()

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    def visualise(
        self,
        frame: np.ndarray,
        result: TraversabilityResult,
        show_sample_region: bool = True,
    ) -> np.ndarray:
        """
        Annotated camera view: floor tint, boundary trace and status banner.
        """
        vis = frame.copy()

        # Tint what is believed to be floor
        if result.floor_mask.any():
            overlay = vis.copy()
            overlay[result.floor_mask] = (0, 220, 0)
            vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)

        # Trace where the floor stops
        b = result.boundary
        pts = [
            (int(c), int(r))
            for c, r, ok, horizon in zip(b.columns, b.rows, b.valid, b.reached_horizon)
            if ok and not horizon
        ]
        for p in pts:
            cv2.circle(vis, p, 2, (0, 0, 255), -1)

        if show_sample_region:
            vis = self.floor_model.draw_sample_region(vis)

        # Status banner, colour-coded by verdict
        colors = {
            Verdict.PROCEED: (0, 200, 0),
            Verdict.PROCEED_SLOWLY: (0, 200, 200),
            Verdict.STOP: (0, 120, 255),
            Verdict.EMERGENCY_STOP: (0, 0, 255),
        }
        state = "LEARNING" if not result.model_ready else result.safety.verdict.name
        color = (200, 200, 0) if not result.model_ready else colors[result.safety.verdict]

        cv2.rectangle(vis, (0, 0), (vis.shape[1], 58), (0, 0, 0), -1)
        cv2.putText(vis, state, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(
            vis, result.safety.reason[:70], (10, 47),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1,
        )
        cv2.putText(
            vis, f"{result.clearance_m:.2f} m", (vis.shape[1] - 90, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
        )

        return vis

    def combined_view(
        self,
        frame: np.ndarray,
        result: TraversabilityResult,
    ) -> np.ndarray:
        """Camera view beside the costmap, for a single window."""
        left = self.visualise(frame, result)
        right = result.costmap.render(scale=4)

        h = left.shape[0]
        scale = h / right.shape[0]
        right = cv2.resize(right, (int(right.shape[1] * scale), h))

        return np.hstack([left, right])
