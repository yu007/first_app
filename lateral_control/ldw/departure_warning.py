"""
Lane Departure Warning (LDW) system.
Implements Euro NCAP compliant LDW with TLC-based detection,
adaptive thresholds for narrow roads, and multi-level warnings.
"""

import math
from dataclasses import dataclass
from typing import Optional

from ..config.vehicle_params import VehicleParams
from ..config.road_params import RoadProfile, RoadType, DrivingSide
from ..utils.coordinate_transform import VehicleState, LaneState, normalize_angle
from ..utils.filters import LowPassFilter, MovingAverage
from .departure_types import (
    DepartureDirection, DepartureSeverity, WarningType,
    DepartureReason, DepartureEvent,
)


@dataclass
class LDWConfig:
    """LDW configuration parameters."""
    # TLC (Time to Line Crossing) thresholds
    tlc_warning: float = 1.5         # s, initial warning
    tlc_imminent: float = 0.8        # s, imminent departure
    tlc_crossing: float = 0.3        # s, actively crossing

    # Lateral offset thresholds (fraction of available space)
    offset_approaching_ratio: float = 0.65   # warn when > 65% toward edge
    offset_imminent_ratio: float = 0.85      # imminent when > 85% toward edge
    offset_crossing_ratio: float = 0.95      # crossing when > 95%

    # Speed thresholds
    min_speed: float = 16.7          # m/s (~60 km/h), LDW activates above this
    min_speed_narrow: float = 8.3    # m/s (~30 km/h), lower threshold for narrow roads

    # Timing
    warning_hold_time: float = 2.0   # s, minimum warning duration
    suppression_time: float = 3.0    # s, time after indicator use to suppress

    # Narrow road adaptation
    narrow_road_width_threshold: float = 3.0  # m, below this -> narrow mode
    narrow_road_offset_bias: float = 0.8      # tighter threshold ratio


class LaneDeportureWarning:
    """
    LDW system with support for:
    - TLC-based departure detection
    - Adaptive thresholds for European/UK narrow roads
    - Turn signal suppression
    - Multi-level warning escalation
    - Driving-side awareness (left/right hand traffic)
    """

    def __init__(
        self,
        vehicle: VehicleParams,
        config: Optional[LDWConfig] = None,
        dt: float = 0.01,
    ):
        self._vehicle = vehicle
        self._config = config or LDWConfig()
        self._dt = dt

        # State
        self._current_event = DepartureEvent()
        self._warning_timer: float = 0.0
        self._suppression_timer: float = 0.0
        self._departure_active: bool = False

        # Filters
        self._lat_vel_filter = LowPassFilter(5.0, dt)
        self._lat_vel_avg = MovingAverage(window_size=10)
        self._offset_filter = LowPassFilter(3.0, dt)

    def update(
        self,
        vehicle_state: VehicleState,
        lane_state: LaneState,
        road_profile: RoadProfile,
        turn_signal_left: bool = False,
        turn_signal_right: bool = False,
        driver_override: bool = False,
    ) -> DepartureEvent:
        """
        Evaluate lane departure status and return warning event.

        Args:
            vehicle_state: Current vehicle state
            lane_state: Lane-relative measurements
            road_profile: Current road profile
            turn_signal_left: Left turn signal active
            turn_signal_right: Right turn signal active
            driver_override: Driver is actively steering

        Returns:
            DepartureEvent with current status and warning level.
        """
        event = DepartureEvent()

        # Check minimum speed
        min_speed = self._get_min_speed(road_profile)
        if vehicle_state.speed < min_speed:
            self._reset_state()
            return event

        # Check lane detection confidence
        if (lane_state.left_line_confidence < 0.3
                and lane_state.right_line_confidence < 0.3):
            self._reset_state()
            return event

        # Compute lateral velocity (rate of change of lateral offset)
        filtered_offset = self._offset_filter.update(lane_state.lateral_offset)
        lateral_velocity = self._lat_vel_filter.update(
            (filtered_offset - self._offset_filter.value) / self._dt
            if self._dt > 0 else 0.0
        )
        # Use a simpler estimate based on heading error and speed
        lat_vel_from_heading = vehicle_state.speed * math.sin(lane_state.heading_error)
        lateral_velocity = self._lat_vel_avg.update(lat_vel_from_heading)

        # Compute available space
        half_vehicle = self._vehicle.vehicle_width / 2.0
        available_left = lane_state.left_line_dist - half_vehicle
        available_right = lane_state.right_line_dist - half_vehicle

        # Determine departure direction
        direction = DepartureDirection.NONE
        relevant_clearance = float("inf")
        relevant_lat_vel = 0.0

        if lateral_velocity > 0.05:  # drifting left
            direction = DepartureDirection.LEFT
            relevant_clearance = available_left
            relevant_lat_vel = lateral_velocity
        elif lateral_velocity < -0.05:  # drifting right
            direction = DepartureDirection.RIGHT
            relevant_clearance = available_right
            relevant_lat_vel = -lateral_velocity  # make positive

        # Compute TLC (Time to Line Crossing)
        tlc = float("inf")
        if relevant_lat_vel > 0.01 and relevant_clearance > 0:
            tlc = relevant_clearance / relevant_lat_vel

        # Compute offset ratio (how close to edge)
        max_offset = lane_state.lane_width / 2.0 - half_vehicle
        if max_offset > 0:
            offset_ratio = abs(lane_state.lateral_offset) / max_offset
        else:
            offset_ratio = 1.0

        # Adapt thresholds for narrow roads
        thresholds = self._get_adaptive_thresholds(road_profile, lane_state)

        # Determine severity
        severity = self._evaluate_severity(tlc, offset_ratio, thresholds)

        # Check for suppression
        is_suppressed = False
        if direction == DepartureDirection.LEFT and turn_signal_left:
            is_suppressed = True
            self._suppression_timer = self._config.suppression_time
        elif direction == DepartureDirection.RIGHT and turn_signal_right:
            is_suppressed = True
            self._suppression_timer = self._config.suppression_time
        elif driver_override:
            is_suppressed = True
        elif self._suppression_timer > 0:
            is_suppressed = True
            self._suppression_timer -= self._dt

        # Determine warning type
        warning = self._determine_warning(severity, is_suppressed, road_profile)

        # Determine departure reason
        reason = self._determine_reason(
            direction, lane_state, road_profile, turn_signal_left, turn_signal_right
        )

        # Compute departure distance (if crossing)
        departure_distance = 0.0
        if severity in (DepartureSeverity.CROSSING, DepartureSeverity.DEPARTED):
            if direction == DepartureDirection.LEFT:
                departure_distance = max(0, half_vehicle - lane_state.left_line_dist)
            else:
                departure_distance = max(0, half_vehicle - lane_state.right_line_dist)

        # Build event
        event.direction = direction
        event.severity = severity
        event.warning = warning
        event.reason = reason
        event.time_to_line_crossing = tlc
        event.lateral_offset = lane_state.lateral_offset
        event.lateral_velocity = lateral_velocity
        event.departure_distance = departure_distance
        event.turn_signal_active = turn_signal_left or turn_signal_right
        event.is_suppressed = is_suppressed

        # Update warning hold timer
        if severity != DepartureSeverity.NONE and not is_suppressed:
            self._warning_timer = self._config.warning_hold_time
        elif self._warning_timer > 0:
            self._warning_timer -= self._dt

        self._current_event = event
        return event

    def _get_min_speed(self, road_profile: RoadProfile) -> float:
        """Get minimum activation speed based on road type."""
        if road_profile.road_type in (
            RoadType.RURAL_NARROW, RoadType.URBAN, RoadType.SINGLE_CARRIAGEWAY
        ):
            return self._config.min_speed_narrow
        return self._config.min_speed

    def _get_adaptive_thresholds(
        self, road_profile: RoadProfile, lane_state: LaneState
    ) -> dict:
        """Adapt warning thresholds based on road conditions."""
        thresholds = {
            "tlc_warning": self._config.tlc_warning,
            "tlc_imminent": self._config.tlc_imminent,
            "tlc_crossing": self._config.tlc_crossing,
            "offset_approaching": self._config.offset_approaching_ratio,
            "offset_imminent": self._config.offset_imminent_ratio,
            "offset_crossing": self._config.offset_crossing_ratio,
        }

        # Narrow road: warn earlier and tighter
        if (lane_state.lane_width < self._config.narrow_road_width_threshold
                or road_profile.road_type == RoadType.RURAL_NARROW):
            bias = self._config.narrow_road_offset_bias
            thresholds["offset_approaching"] *= bias
            thresholds["offset_imminent"] *= bias
            thresholds["offset_crossing"] *= bias
            thresholds["tlc_warning"] *= 1.3   # earlier warning
            thresholds["tlc_imminent"] *= 1.2

        # Roundabout: wider tolerance (lateral movement is expected)
        if road_profile.road_type == RoadType.ROUNDABOUT:
            thresholds["offset_approaching"] = 0.90
            thresholds["offset_imminent"] = 0.95
            thresholds["tlc_warning"] *= 0.7

        return thresholds

    def _evaluate_severity(
        self, tlc: float, offset_ratio: float, thresholds: dict
    ) -> DepartureSeverity:
        """Evaluate departure severity based on TLC and offset ratio."""
        # TLC-based evaluation
        tlc_severity = DepartureSeverity.NONE
        if tlc < thresholds["tlc_crossing"]:
            tlc_severity = DepartureSeverity.CROSSING
        elif tlc < thresholds["tlc_imminent"]:
            tlc_severity = DepartureSeverity.IMMINENT
        elif tlc < thresholds["tlc_warning"]:
            tlc_severity = DepartureSeverity.APPROACHING

        # Offset-based evaluation
        offset_severity = DepartureSeverity.NONE
        if offset_ratio > thresholds["offset_crossing"]:
            offset_severity = DepartureSeverity.CROSSING
        elif offset_ratio > thresholds["offset_imminent"]:
            offset_severity = DepartureSeverity.IMMINENT
        elif offset_ratio > thresholds["offset_approaching"]:
            offset_severity = DepartureSeverity.APPROACHING

        # Return the more severe of the two
        return max(tlc_severity, offset_severity, key=lambda s: s.value)

    def _determine_warning(
        self,
        severity: DepartureSeverity,
        is_suppressed: bool,
        road_profile: RoadProfile,
    ) -> WarningType:
        """Determine appropriate warning type."""
        if is_suppressed or severity == DepartureSeverity.NONE:
            return WarningType.NONE

        if severity == DepartureSeverity.APPROACHING:
            return WarningType.VISUAL_ONLY

        if severity == DepartureSeverity.IMMINENT:
            return WarningType.VISUAL_AND_HAPTIC

        if severity in (DepartureSeverity.CROSSING, DepartureSeverity.DEPARTED):
            # On narrow roads and roundabouts, use corrective steering
            if road_profile.road_type in (
                RoadType.RURAL_NARROW, RoadType.ROUNDABOUT,
                RoadType.SINGLE_CARRIAGEWAY
            ):
                return WarningType.CORRECTIVE_STEER
            return WarningType.VISUAL_HAPTIC_AUDIBLE

        return WarningType.NONE

    def _determine_reason(
        self,
        direction: DepartureDirection,
        lane_state: LaneState,
        road_profile: RoadProfile,
        signal_left: bool,
        signal_right: bool,
    ) -> DepartureReason:
        """Attempt to determine root cause of departure."""
        if direction == DepartureDirection.NONE:
            return DepartureReason.NONE

        # Check if on a narrow road
        half_vehicle = self._vehicle.vehicle_width / 2.0
        if lane_state.lane_width < self._vehicle.vehicle_width + 0.5:
            return DepartureReason.NARROW_ROAD

        # Check if cutting a curve
        if (lane_state.road_curvature > 0.005  # curving left
                and direction == DepartureDirection.RIGHT):
            return DepartureReason.CURVE_CUTTING
        if (lane_state.road_curvature < -0.005  # curving right
                and direction == DepartureDirection.LEFT):
            return DepartureReason.CURVE_CUTTING

        # Default to inattention
        return DepartureReason.DRIVER_INATTENTION

    def _reset_state(self):
        """Reset internal state when LDW is not active."""
        self._current_event = DepartureEvent()
        self._warning_timer = 0.0
        self._departure_active = False

    @property
    def current_event(self) -> DepartureEvent:
        return self._current_event

    @property
    def is_warning_active(self) -> bool:
        return self._warning_timer > 0
