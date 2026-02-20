"""
Lane Departure Warning types and severity levels.
Compliant with Euro NCAP L2+ LDW requirements.
"""

from dataclasses import dataclass
from enum import Enum, auto


class DepartureDirection(Enum):
    NONE = auto()
    LEFT = auto()
    RIGHT = auto()


class DepartureSeverity(Enum):
    """Severity levels for lane departure."""
    NONE = auto()           # No departure detected
    APPROACHING = auto()    # Vehicle drifting toward lane edge
    IMMINENT = auto()       # About to cross lane marking
    CROSSING = auto()       # Actively crossing lane marking
    DEPARTED = auto()        # Vehicle has crossed lane marking


class WarningType(Enum):
    """Type of warning to issue."""
    NONE = auto()
    VISUAL_ONLY = auto()            # HMI visual indicator
    VISUAL_AND_HAPTIC = auto()      # Visual + steering wheel vibration
    VISUAL_HAPTIC_AUDIBLE = auto()  # Visual + haptic + audible alert
    CORRECTIVE_STEER = auto()       # Active steering correction (LKA)


class DepartureReason(Enum):
    """Root cause of lane departure."""
    NONE = auto()
    DRIVER_INATTENTION = auto()  # Drifting without indicator
    WIND_GUST = auto()           # Sudden lateral disturbance
    ROAD_CAMBER = auto()         # Road surface slope
    NARROW_ROAD = auto()         # Insufficient lane width
    CURVE_CUTTING = auto()       # Cutting an inside curve


@dataclass
class DepartureEvent:
    """Represents a single lane departure event."""
    direction: DepartureDirection = DepartureDirection.NONE
    severity: DepartureSeverity = DepartureSeverity.NONE
    warning: WarningType = WarningType.NONE
    reason: DepartureReason = DepartureReason.NONE

    # Metrics
    time_to_line_crossing: float = float("inf")  # seconds (TLC)
    lateral_offset: float = 0.0                    # m from lane center
    lateral_velocity: float = 0.0                  # m/s toward lane edge
    departure_distance: float = 0.0                # m past lane marking (if crossing)

    # State
    turn_signal_active: bool = False   # suppress warning if indicator is on
    is_suppressed: bool = False        # warning suppressed (indicator, override, etc.)
