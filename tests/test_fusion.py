"""
Tests for the vision/physical-sensor safety layer.

The property under test is the veto: no combination of confident vision may
authorise driving when a physical sensor says there is no floor.
"""

import pytest

from veloguard.traversability.fusion import (
    Disagreement,
    ProximityReading,
    SafetySupervisor,
    Verdict,
)


@pytest.fixture
def supervisor():
    return SafetySupervisor(stop_distance_m=0.15, caution_distance_m=0.40)


# ----------------------------------------------------------------------
# The physical veto
# ----------------------------------------------------------------------

def test_cliff_sensor_overrides_confident_vision(supervisor):
    """
    The critical case. Vision is certain the floor runs for two metres; the
    infrared sensor says there is nothing underneath. The robot must stop.
    """
    decision = supervisor.evaluate(
        vision_clearance_m=2.0,
        reading=ProximityReading(cliff_detected=True),
    )

    assert decision.verdict is Verdict.EMERGENCY_STOP
    assert decision.is_emergency
    assert not decision.may_drive
    assert decision.disagreement is Disagreement.CLIFF_UNSEEN


def test_cliff_detected_never_trusted_for_learning(supervisor):
    """A frame where the robot fell must never become floor training data."""
    decision = supervisor.evaluate(2.0, ProximityReading(cliff_detected=True))
    assert decision.trust_vision_for_learning is False


def test_cliff_agreeing_with_vision_is_not_a_disagreement(supervisor):
    """When vision also saw the drop, there is nothing to flag."""
    decision = supervisor.evaluate(0.1, ProximityReading(cliff_detected=True))
    assert decision.verdict is Verdict.EMERGENCY_STOP
    assert decision.disagreement is Disagreement.NONE


# ----------------------------------------------------------------------
# Wheel slip
# ----------------------------------------------------------------------

def test_wheel_slip_stops_and_blocks_learning(supervisor):
    decision = supervisor.evaluate(2.0, ProximityReading(wheel_slip=True))

    assert decision.verdict is Verdict.STOP
    assert decision.trust_vision_for_learning is False
    assert decision.disagreement is Disagreement.PHANTOM_HAZARD


# ----------------------------------------------------------------------
# Sonar catching what vision missed
# ----------------------------------------------------------------------

def test_sonar_catches_obstacle_vision_missed(supervisor):
    """Glass and thin objects are easier to hear than to see."""
    decision = supervisor.evaluate(
        vision_clearance_m=1.5,
        reading=ProximityReading(obstacle_distance_m=0.10),
    )

    assert decision.verdict is Verdict.STOP
    assert decision.disagreement is Disagreement.OBSTACLE_UNSEEN
    assert "missed" in decision.reason


def test_sonar_and_vision_agreeing_is_not_a_disagreement(supervisor):
    decision = supervisor.evaluate(
        vision_clearance_m=0.12,
        reading=ProximityReading(obstacle_distance_m=0.10),
    )
    assert decision.verdict is Verdict.STOP
    assert decision.disagreement is Disagreement.NONE


# ----------------------------------------------------------------------
# Surface hazards: the case sonar cannot see
# ----------------------------------------------------------------------

def test_floor_ending_with_nothing_standing_is_a_surface_hazard(supervisor):
    """
    Vision says the floor stops, sonar hears nothing at height. That is a drop,
    a spill or a change of surface - exactly the class of hazard an ultrasonic
    sensor alone would drive straight into.
    """
    decision = supervisor.evaluate(
        vision_clearance_m=0.05,
        reading=ProximityReading(obstacle_distance_m=None),
    )

    assert decision.verdict is Verdict.STOP
    assert decision.disagreement is Disagreement.SURFACE_HAZARD
    assert "drop" in decision.reason or "surface" in decision.reason


def test_floor_ending_at_a_wall_is_an_ordinary_stop(supervisor):
    """Sonar confirms something is standing there, so it is just a wall."""
    decision = supervisor.evaluate(
        vision_clearance_m=0.10,
        reading=ProximityReading(obstacle_distance_m=0.20),
    )

    assert decision.verdict is Verdict.STOP
    assert decision.disagreement is Disagreement.NONE


# ----------------------------------------------------------------------
# Normal operation
# ----------------------------------------------------------------------

def test_all_clear_proceeds(supervisor):
    decision = supervisor.evaluate(
        vision_clearance_m=1.8,
        reading=ProximityReading(obstacle_distance_m=1.5),
    )

    assert decision.verdict is Verdict.PROCEED
    assert decision.may_drive
    assert decision.trust_vision_for_learning is True


def test_something_near_slows_down(supervisor):
    decision = supervisor.evaluate(
        vision_clearance_m=0.30,
        reading=ProximityReading(obstacle_distance_m=0.35),
    )

    assert decision.verdict is Verdict.PROCEED_SLOWLY
    assert decision.may_drive


def test_unready_vision_proceeds_slowly(supervisor):
    """Before the floor model has learned anything, creep rather than trust it."""
    decision = supervisor.evaluate(
        vision_clearance_m=0.0,
        reading=ProximityReading(),
        vision_ready=False,
    )

    assert decision.verdict is Verdict.PROCEED_SLOWLY
    assert decision.may_drive


def test_cliff_still_vetoes_while_vision_is_unready(supervisor):
    """The physical veto does not wait for the vision model to be ready."""
    decision = supervisor.evaluate(
        vision_clearance_m=0.0,
        reading=ProximityReading(cliff_detected=True),
        vision_ready=False,
    )

    assert decision.verdict is Verdict.EMERGENCY_STOP


# ----------------------------------------------------------------------
# Invariants
# ----------------------------------------------------------------------

@pytest.mark.parametrize("clearance", [0.0, 0.05, 0.5, 1.0, 5.0])
@pytest.mark.parametrize("sonar", [None, 0.05, 0.5, 2.0])
@pytest.mark.parametrize("ready", [True, False])
def test_cliff_always_wins(supervisor, clearance, sonar, ready):
    """
    Exhaustive check of the veto across the whole input space: there is no
    combination of vision and sonar that permits driving over a cliff.
    """
    decision = supervisor.evaluate(
        vision_clearance_m=clearance,
        reading=ProximityReading(cliff_detected=True, obstacle_distance_m=sonar),
        vision_ready=ready,
    )

    assert decision.verdict is Verdict.EMERGENCY_STOP
    assert not decision.may_drive


@pytest.mark.parametrize("clearance", [0.0, 0.1, 0.5, 2.0])
def test_every_decision_carries_a_reason(supervisor, clearance):
    decision = supervisor.evaluate(clearance, ProximityReading())
    assert decision.reason
