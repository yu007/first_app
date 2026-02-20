"""
Narrow road handling for European and UK roads.
Manages lane positioning strategy when roads are too narrow for
comfortable lane centering.
"""

import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from ..config.vehicle_params import VehicleParams
from ..config.road_params import RoadProfile, RoadType, DrivingSide, CountryProfile
from ..utils.coordinate_transform import VehicleState, LaneState
from ..core.lateral_controller import LateralController, ControllerMode


class NarrowRoadStrategy(Enum):
    """Strategy for handling narrow roads."""
    CENTER = auto()              # Stay centered (default)
    OFFSET_AWAY_FROM_CENTER = auto()  # Move away from center line (oncoming traffic)
    OFFSET_AWAY_FROM_EDGE = auto()    # Move away from road edge (hedgerows, walls)
    SINGLE_TRACK = auto()        # Single-track road, use passing places
    DYNAMIC_OFFSET = auto()      # Dynamically adjust based on oncoming detection


class OncomingStatus(Enum):
    """Status of oncoming traffic detection."""
    NONE = auto()
    DETECTED_FAR = auto()    # >50m
    DETECTED_NEAR = auto()   # <50m
    PASSING = auto()         # Currently passing


@dataclass
class NarrowRoadState:
    """State of narrow road handling."""
    is_narrow: bool = False
    effective_lane_width: float = 3.5     # m
    strategy: NarrowRoadStrategy = NarrowRoadStrategy.CENTER
    target_offset: float = 0.0            # m, desired offset from lane center
    oncoming_status: OncomingStatus = OncomingStatus.NONE
    available_clearance_left: float = 1.0  # m
    available_clearance_right: float = 1.0 # m
    speed_recommendation: float = 30.0     # m/s, recommended max speed


class NarrowRoadHandler:
    """
    Handles lateral positioning on narrow European and UK roads.

    Key behaviors:
    - UK: Left-hand driving, offset toward left (nearside) on narrow roads
    - EU: Right-hand driving, offset toward right (nearside) on narrow roads
    - Detects single-track situations and reduces speed recommendation
    - Adjusts offset when oncoming traffic is detected
    - Manages clearance to hedgerows, walls, and parked vehicles
    """

    # Width thresholds
    NARROW_THRESHOLD = 3.0       # m, lane width below this is "narrow"
    VERY_NARROW_THRESHOLD = 2.5  # m, below this is "very narrow"
    SINGLE_TRACK_THRESHOLD = 4.5 # m, total road width for single track

    # Safety margins
    MIN_CLEARANCE = 0.20         # m, absolute minimum to any obstacle
    COMFORT_CLEARANCE = 0.30     # m, preferred clearance
    ONCOMING_CLEARANCE = 0.40    # m, extra clearance when passing oncoming

    def __init__(self, vehicle: VehicleParams, dt: float = 0.01):
        self._vehicle = vehicle
        self._dt = dt
        self._state = NarrowRoadState()
        self._offset_ramp_rate = 0.3  # m/s, rate of offset change

    @property
    def state(self) -> NarrowRoadState:
        return self._state

    def update(
        self,
        vehicle_state: VehicleState,
        lane_state: LaneState,
        road_profile: RoadProfile,
        oncoming_detected: bool = False,
        oncoming_distance: float = float("inf"),
        obstacle_left: Optional[float] = None,   # m, distance to left obstacle
        obstacle_right: Optional[float] = None,   # m, distance to right obstacle
    ) -> NarrowRoadState:
        """
        Update narrow road handling state.

        Returns:
            NarrowRoadState with positioning strategy and target offset.
        """
        half_vehicle = self._vehicle.vehicle_width / 2.0
        lane_width = lane_state.lane_width

        # Determine if road is narrow
        self._state.effective_lane_width = lane_width
        self._state.is_narrow = lane_width < self.NARROW_THRESHOLD

        # Compute available clearances
        self._state.available_clearance_left = lane_state.left_line_dist - half_vehicle
        self._state.available_clearance_right = lane_state.right_line_dist - half_vehicle

        # Account for physical obstacles if detected
        if obstacle_left is not None:
            self._state.available_clearance_left = min(
                self._state.available_clearance_left,
                obstacle_left - half_vehicle
            )
        if obstacle_right is not None:
            self._state.available_clearance_right = min(
                self._state.available_clearance_right,
                obstacle_right - half_vehicle
            )

        # Update oncoming status
        self._state.oncoming_status = self._classify_oncoming(
            oncoming_detected, oncoming_distance
        )

        # Choose strategy
        if not self._state.is_narrow:
            self._state.strategy = NarrowRoadStrategy.CENTER
            self._state.target_offset = 0.0
        elif lane_width < self.VERY_NARROW_THRESHOLD:
            self._state.strategy = NarrowRoadStrategy.SINGLE_TRACK
            self._state.target_offset = self._compute_single_track_offset(
                road_profile, lane_state
            )
        elif oncoming_detected:
            self._state.strategy = NarrowRoadStrategy.DYNAMIC_OFFSET
            self._state.target_offset = self._compute_oncoming_offset(
                road_profile, lane_state, oncoming_distance
            )
        else:
            self._state.strategy = NarrowRoadStrategy.OFFSET_AWAY_FROM_CENTER
            self._state.target_offset = self._compute_nearside_offset(
                road_profile, lane_state
            )

        # Compute speed recommendation
        self._state.speed_recommendation = self._recommend_speed(
            lane_width, road_profile, vehicle_state.speed
        )

        return self._state

    def get_controller_mode(self) -> ControllerMode:
        """Get the appropriate controller mode for current narrow road state."""
        if self._state.is_narrow:
            return ControllerMode.NARROW_ROAD
        return ControllerMode.LANE_CENTERING

    def _classify_oncoming(
        self, detected: bool, distance: float
    ) -> OncomingStatus:
        """Classify oncoming traffic status."""
        if not detected:
            return OncomingStatus.NONE
        if distance < 10.0:
            return OncomingStatus.PASSING
        if distance < 50.0:
            return OncomingStatus.DETECTED_NEAR
        return OncomingStatus.DETECTED_FAR

    def _compute_nearside_offset(
        self, road_profile: RoadProfile, lane_state: LaneState
    ) -> float:
        """Compute offset toward the nearside (away from oncoming traffic lane).

        UK (left-hand drive): nearside = left, so offset positive (left)
        EU (right-hand drive): nearside = right, so offset negative (right)
        """
        half_vehicle = self._vehicle.vehicle_width / 2.0
        max_offset = (lane_state.lane_width / 2.0) - half_vehicle - self.COMFORT_CLEARANCE

        # Offset magnitude: proportional to how narrow the road is
        narrowness = max(0, self.NARROW_THRESHOLD - lane_state.lane_width)
        offset_magnitude = min(max_offset, 0.15 + 0.3 * narrowness)

        if road_profile.driving_side == DrivingSide.LEFT:
            # UK: move toward left (nearside)
            return offset_magnitude
        else:
            # EU: move toward right (nearside)
            return -offset_magnitude

    def _compute_oncoming_offset(
        self, road_profile: RoadProfile, lane_state: LaneState,
        oncoming_distance: float,
    ) -> float:
        """Compute offset when oncoming traffic is detected."""
        half_vehicle = self._vehicle.vehicle_width / 2.0

        # Move further toward nearside when oncoming traffic approaches
        base_offset = self._compute_nearside_offset(road_profile, lane_state)

        # Additional offset based on proximity
        if oncoming_distance < 30.0:
            proximity_factor = max(0, 1.0 - oncoming_distance / 30.0)
            additional = self.ONCOMING_CLEARANCE * proximity_factor

            if road_profile.driving_side == DrivingSide.LEFT:
                return base_offset + additional
            else:
                return base_offset - additional

        return base_offset

    def _compute_single_track_offset(
        self, road_profile: RoadProfile, lane_state: LaneState
    ) -> float:
        """Compute offset for single-track roads (e.g., UK country lanes)."""
        # On single-track roads, center in the available space
        # but bias slightly to the nearside
        half_vehicle = self._vehicle.vehicle_width / 2.0
        available = lane_state.lane_width - self._vehicle.vehicle_width

        if available < 2 * self.MIN_CLEARANCE:
            # Extremely narrow: just center
            return 0.0

        # Small nearside bias
        bias = 0.1  # m
        if road_profile.driving_side == DrivingSide.LEFT:
            return bias
        else:
            return -bias

    def _recommend_speed(
        self, lane_width: float, road_profile: RoadProfile, current_speed: float
    ) -> float:
        """Recommend maximum speed for narrow road conditions."""
        # Start with road speed limit
        max_speed = road_profile.speed_limit

        if lane_width < self.VERY_NARROW_THRESHOLD:
            # Very narrow: limit to 30 km/h
            max_speed = min(max_speed, 8.3)
        elif lane_width < self.NARROW_THRESHOLD:
            # Narrow: limit to 50 km/h
            max_speed = min(max_speed, 13.9)

        # Further reduce if oncoming traffic is near
        if self._state.oncoming_status == OncomingStatus.PASSING:
            max_speed = min(max_speed, 8.3)  # ~30 km/h while passing
        elif self._state.oncoming_status == OncomingStatus.DETECTED_NEAR:
            max_speed = min(max_speed, 11.1)  # ~40 km/h

        return max_speed
