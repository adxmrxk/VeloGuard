"""
Cross-checking vision against physical sensors.

Vision sees far but lies confidently. A downward infrared sensor sees almost
nothing but is very hard to fool. Used together they cover each other's
failures, and the disagreements between them are informative in their own
right.

The rule that matters: **vision is never allowed to authorise driving over a
cliff.** It plans the route; the physical sensors hold a veto. That division is
what lets the vision layer be imperfect - which it will be, on glass, on dark
carpet, on a shadow that looks like a hole - without the robot falling down the
stairs.

This module is deliberately hardware-agnostic. `ProximityReading` is a plain
snapshot, so the Elegoo's line-tracking infrared and ultrasonic sensors, a
simulator, or a recorded log all feed the same logic.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Verdict(Enum):
    """What the robot should do, in decreasing order of freedom."""

    PROCEED = "proceed"            # everything agrees the way is clear
    PROCEED_SLOWLY = "slow"        # passable, but something is uncertain
    STOP = "stop"                  # do not drive forward
    EMERGENCY_STOP = "estop"       # physical sensor veto; stop immediately


class Disagreement(Enum):
    """How vision and the physical sensors differ, when they do."""

    NONE = "none"
    CLIFF_UNSEEN = "cliff_unseen"           # IR found a drop vision missed
    OBSTACLE_UNSEEN = "obstacle_unseen"     # sonar found something vision missed
    PHANTOM_HAZARD = "phantom_hazard"       # vision flagged ground sensors like
    SURFACE_HAZARD = "surface_hazard"       # floor ends but nothing is standing there


@dataclass
class ProximityReading:
    """
    A snapshot of the non-visual sensors.

    Args:
        cliff_detected: True when a downward infrared sensor gets no return,
            meaning there is no floor beneath it. On the Elegoo kit these are
            the line-tracking sensors, which point at the ground and therefore
            work as cliff detectors.
        obstacle_distance_m: Forward ultrasonic range, or None if nothing is
            within range. Note this only sees objects tall enough to reflect,
            so it is blind to drops and to anything flat.
        wheel_slip: True when the wheels turned but the robot did not move as
            expected - evidence the surface is not what it looked like.
    """

    cliff_detected: bool = False
    obstacle_distance_m: Optional[float] = None
    wheel_slip: bool = False


@dataclass
class SafetyDecision:
    """The supervisor's verdict, with enough context to log or display it."""

    verdict: Verdict
    disagreement: Disagreement
    reason: str
    trust_vision_for_learning: bool

    @property
    def may_drive(self) -> bool:
        return self.verdict in (Verdict.PROCEED, Verdict.PROCEED_SLOWLY)

    @property
    def is_emergency(self) -> bool:
        return self.verdict is Verdict.EMERGENCY_STOP


class SafetySupervisor:
    """
    Reconciles the vision costmap with the physical sensors.

    Args:
        stop_distance_m: Ultrasonic range at or below which the robot stops.
        caution_distance_m: Range below which it proceeds slowly.
        vision_agreement_tolerance_m: How far vision and sonar may disagree
            about an obstacle's distance before it counts as a disagreement.
    """

    def __init__(
        self,
        stop_distance_m: float = 0.15,
        caution_distance_m: float = 0.40,
        vision_agreement_tolerance_m: float = 0.25,
    ):
        self.stop_distance_m = stop_distance_m
        self.caution_distance_m = caution_distance_m
        self.vision_agreement_tolerance_m = vision_agreement_tolerance_m

    def evaluate(
        self,
        vision_clearance_m: float,
        reading: ProximityReading,
        vision_ready: bool = True,
    ) -> SafetyDecision:
        """
        Decide whether it is safe to drive forward.

        Args:
            vision_clearance_m: Distance the costmap says is clear ahead.
            reading: Current physical sensor snapshot.
            vision_ready: False while the floor model is still learning, in
                which case vision carries no authority yet.

        Returns:
            SafetyDecision.
        """
        # 1. Physical veto. Nothing vision believes can override this, because
        #    a camera cannot be trusted to see the absence of floor.
        if reading.cliff_detected:
            saw_it = vision_clearance_m <= self.caution_distance_m
            return SafetyDecision(
                verdict=Verdict.EMERGENCY_STOP,
                disagreement=Disagreement.NONE if saw_it else Disagreement.CLIFF_UNSEEN,
                reason=(
                    "cliff sensor triggered - no floor beneath the robot"
                    if saw_it else
                    f"cliff sensor triggered while vision reported "
                    f"{vision_clearance_m:.2f} m clear - vision missed a drop"
                ),
                trust_vision_for_learning=False,
            )

        # 2. Wheel slip means the surface was not what it appeared to be, so
        #    the floor model must not learn from this frame.
        if reading.wheel_slip:
            return SafetyDecision(
                verdict=Verdict.STOP,
                disagreement=Disagreement.PHANTOM_HAZARD,
                reason="wheel slip - surface is not behaving like the floor it looked like",
                trust_vision_for_learning=False,
            )

        sonar = reading.obstacle_distance_m

        # 3. Sonar sees something close that vision did not. Glass, chair legs
        #    and thin cables are all easier to hear than to see.
        if sonar is not None and sonar <= self.stop_distance_m:
            missed = vision_clearance_m > sonar + self.vision_agreement_tolerance_m
            return SafetyDecision(
                verdict=Verdict.STOP,
                disagreement=Disagreement.OBSTACLE_UNSEEN if missed else Disagreement.NONE,
                reason=(
                    f"obstacle {sonar:.2f} m ahead"
                    if not missed else
                    f"obstacle {sonar:.2f} m ahead that vision missed "
                    f"(vision said {vision_clearance_m:.2f} m)"
                ),
                trust_vision_for_learning=False,
            )

        # 4. Vision says the floor ends but sonar hears nothing standing there.
        #    Something is wrong with the ground itself rather than on it: a
        #    drop, a spill, a change of surface. Stop, but say which.
        if vision_ready and vision_clearance_m <= self.stop_distance_m:
            nothing_standing = sonar is None or sonar > self.caution_distance_m
            return SafetyDecision(
                verdict=Verdict.STOP,
                disagreement=(
                    Disagreement.SURFACE_HAZARD if nothing_standing else Disagreement.NONE
                ),
                reason=(
                    "floor ends just ahead with nothing standing there - "
                    "likely a drop or a change of surface"
                    if nothing_standing else
                    f"floor ends {vision_clearance_m:.2f} m ahead"
                ),
                trust_vision_for_learning=True,
            )

        # 5. Still learning: creep rather than trust an unproven model.
        if not vision_ready:
            return SafetyDecision(
                verdict=Verdict.PROCEED_SLOWLY,
                disagreement=Disagreement.NONE,
                reason="floor model still learning - proceeding slowly",
                trust_vision_for_learning=True,
            )

        # 6. Something is near but not yet dangerous.
        if (sonar is not None and sonar <= self.caution_distance_m) or (
            vision_clearance_m <= self.caution_distance_m
        ):
            return SafetyDecision(
                verdict=Verdict.PROCEED_SLOWLY,
                disagreement=Disagreement.NONE,
                reason=f"clearance {min(vision_clearance_m, sonar or 99):.2f} m - slowing",
                trust_vision_for_learning=True,
            )

        # 7. Everything agrees.
        return SafetyDecision(
            verdict=Verdict.PROCEED,
            disagreement=Disagreement.NONE,
            reason=f"clear for {vision_clearance_m:.2f} m",
            trust_vision_for_learning=True,
        )
