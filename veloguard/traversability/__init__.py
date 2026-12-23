"""
Traversability estimation: deciding where the robot can safely drive.

Rather than enumerating hazards and training a detector for each one, this
package models what *safe ground* looks like and treats everything else as
unknown. A hazard nobody anticipated still stops the robot, instead of being
invisible because it was absent from the training set.

The stages, in the order a frame passes through them:

1. `calibration`      - camera intrinsics and pose above the floor
2. `floor_model`      - self-supervised model of proven-safe floor
3. `ground_projection`- pixels to metres, and where the floor stops
4. `costmap`          - graded grid of where it is safe to drive
5. `fusion`           - cross-check vision against the physical sensors
6. `planner`          - choose an arc, or route around a hazard

`pipeline.TraversabilityPipeline` runs all of it for a single frame.
"""

from .calibration import CameraCalibration, ChessboardCalibrator
from .costmap import COST_FREE, COST_LETHAL, Costmap, CostmapConfig
from .floor_model import FloorModelConfig, SelfSupervisedFloorModel
from .fusion import (
    Disagreement,
    ProximityReading,
    SafetyDecision,
    SafetySupervisor,
    Verdict,
)
from .ground_projection import (
    FreeSpaceBoundary,
    GroundPlane,
    extract_free_space,
)
from .pipeline import TraversabilityPipeline, TraversabilityResult
from .planner import HeadingChoice, choose_heading, plan_path

__all__ = [
    # Calibration
    "CameraCalibration",
    "ChessboardCalibrator",
    # Floor model
    "SelfSupervisedFloorModel",
    "FloorModelConfig",
    # Geometry
    "GroundPlane",
    "FreeSpaceBoundary",
    "extract_free_space",
    # Costmap
    "Costmap",
    "CostmapConfig",
    "COST_FREE",
    "COST_LETHAL",
    # Fusion
    "SafetySupervisor",
    "SafetyDecision",
    "ProximityReading",
    "Verdict",
    "Disagreement",
    # Planning
    "choose_heading",
    "plan_path",
    "HeadingChoice",
    # Pipeline
    "TraversabilityPipeline",
    "TraversabilityResult",
]
