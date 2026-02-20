"""
Roundabout detection, path planning, and lateral control adaptation.
Supports both UK (clockwise, left-hand traffic) and EU (counter-clockwise) roundabouts.
"""

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional, Tuple

from ..config.vehicle_params import VehicleParams
from ..config.road_params import RoadProfile, RoadType, DrivingSide, CountryProfile
from ..utils.coordinate_transform import (
    VehicleState, LaneState, Pose2D, normalize_angle,
)
from ..core.lateral_controller import ControllerMode


class RoundaboutPhase(Enum):
    """Current phase of roundabout traversal."""
    NOT_IN_ROUNDABOUT = auto()
    APPROACHING = auto()       # Approaching the roundabout, preparing to enter
    ENTERING = auto()          # Transitioning from approach road to circulatory
    CIRCULATING = auto()       # Driving around the roundabout
    EXITING = auto()           # Transitioning from circulatory to exit road
    DEPARTED = auto()          # Just left the roundabout


class RoundaboutLane(Enum):
    """Lane position within the roundabout."""
    INNER = auto()    # Inner lane (for 2nd+ exit or U-turn)
    OUTER = auto()    # Outer lane (for 1st exit or straight)
    SINGLE = auto()   # Single-lane roundabout


@dataclass
class RoundaboutGeometry:
    """Geometric description of a roundabout."""
    center_x: float = 0.0       # m, global X of roundabout center
    center_y: float = 0.0       # m, global Y of roundabout center
    inner_radius: float = 10.0  # m, inner kerb radius
    outer_radius: float = 20.0  # m, outer kerb radius
    num_exits: int = 4           # number of exits
    exit_angles: List[float] = field(default_factory=lambda: [0, math.pi/2, math.pi, 3*math.pi/2])
    num_lanes: int = 2           # lanes in circulatory carriageway
    is_mini: bool = False        # mini-roundabout (UK: < 4m center island)
    entry_deflection: float = math.radians(30)  # angle change at entry

    @property
    def circulatory_width(self) -> float:
        """Width of circulatory carriageway."""
        return self.outer_radius - self.inner_radius

    @property
    def lane_width(self) -> float:
        """Width per lane in circulatory carriageway."""
        return self.circulatory_width / self.num_lanes


@dataclass
class RoundaboutState:
    """Current roundabout traversal state."""
    phase: RoundaboutPhase = RoundaboutPhase.NOT_IN_ROUNDABOUT
    lane: RoundaboutLane = RoundaboutLane.OUTER
    geometry: Optional[RoundaboutGeometry] = None
    current_angle: float = 0.0          # rad, angle around roundabout from entry
    target_exit_index: int = 0          # which exit to take (0-based)
    distance_to_entry: float = float("inf")  # m
    distance_to_exit: float = float("inf")   # m
    target_radius: float = 15.0         # m, desired radius of travel
    target_curvature: float = 0.0       # 1/m
    speed_limit: float = 13.9           # m/s (~50 km/h)
    driving_side: DrivingSide = DrivingSide.RIGHT


class RoundaboutController:
    """
    Roundabout detection and lateral control adaptation.

    Handles:
    - UK roundabouts (clockwise circulation, give way to right)
    - EU roundabouts (counter-clockwise circulation, give way to left)
    - Mini-roundabouts (common in UK)
    - Multi-lane roundabouts with lane selection
    - Entry/exit path blending
    """

    # Detection thresholds
    APPROACH_DISTANCE = 50.0     # m, start preparation
    ENTRY_DISTANCE = 10.0        # m, switch to entering phase
    EXIT_PREP_ANGLE = math.radians(30)  # prepare for exit 30 degrees before

    # Speed limits
    MINI_ROUNDABOUT_SPEED = 5.6  # m/s (~20 km/h)
    SMALL_ROUNDABOUT_SPEED = 8.3 # m/s (~30 km/h)
    LARGE_ROUNDABOUT_SPEED = 13.9  # m/s (~50 km/h)

    def __init__(self, vehicle: VehicleParams, dt: float = 0.01):
        self._vehicle = vehicle
        self._dt = dt
        self._state = RoundaboutState()
        self._entry_pose: Optional[Pose2D] = None
        self._phase_timer: float = 0.0

    @property
    def state(self) -> RoundaboutState:
        return self._state

    def update(
        self,
        vehicle_state: VehicleState,
        lane_state: LaneState,
        road_profile: RoadProfile,
        roundabout_geometry: Optional[RoundaboutGeometry] = None,
        target_exit: int = 0,
        roundabout_detected: bool = False,
        distance_to_roundabout: float = float("inf"),
    ) -> RoundaboutState:
        """
        Update roundabout state machine.

        Args:
            vehicle_state: Current vehicle state
            lane_state: Lane measurements
            road_profile: Current road profile
            roundabout_geometry: Geometry from map/perception (None if not available)
            target_exit: Target exit index (0-based)
            roundabout_detected: Whether roundabout is detected ahead
            distance_to_roundabout: Distance to roundabout entry

        Returns:
            Updated RoundaboutState
        """
        self._state.driving_side = road_profile.driving_side
        self._state.target_exit_index = target_exit
        self._phase_timer += self._dt

        if roundabout_geometry:
            self._state.geometry = roundabout_geometry

        # State machine
        if self._state.phase == RoundaboutPhase.NOT_IN_ROUNDABOUT:
            self._handle_not_in_roundabout(
                vehicle_state, roundabout_detected, distance_to_roundabout
            )
        elif self._state.phase == RoundaboutPhase.APPROACHING:
            self._handle_approaching(
                vehicle_state, distance_to_roundabout
            )
        elif self._state.phase == RoundaboutPhase.ENTERING:
            self._handle_entering(vehicle_state, lane_state)
        elif self._state.phase == RoundaboutPhase.CIRCULATING:
            self._handle_circulating(vehicle_state, lane_state)
        elif self._state.phase == RoundaboutPhase.EXITING:
            self._handle_exiting(vehicle_state, lane_state)
        elif self._state.phase == RoundaboutPhase.DEPARTED:
            self._handle_departed(vehicle_state)

        # Update speed limit based on geometry
        self._update_speed_limit()

        # Update target curvature
        if self._state.target_radius > 0:
            self._state.target_curvature = 1.0 / self._state.target_radius

        return self._state

    def get_controller_mode(self) -> ControllerMode:
        """Get appropriate controller mode."""
        if self._state.phase in (
            RoundaboutPhase.ENTERING,
            RoundaboutPhase.CIRCULATING,
            RoundaboutPhase.EXITING,
        ):
            return ControllerMode.ROUNDABOUT
        return ControllerMode.LANE_CENTERING

    def get_target_curvature(self) -> float:
        """Get target curvature for feedforward control."""
        return self._state.target_curvature

    def get_lane_offset(self) -> float:
        """Get target lane offset within the roundabout."""
        if self._state.geometry is None:
            return 0.0

        geo = self._state.geometry

        if self._state.lane == RoundaboutLane.OUTER:
            # Outer lane: travel at outer_radius - half lane width
            target_r = geo.outer_radius - geo.lane_width / 2.0
        elif self._state.lane == RoundaboutLane.INNER:
            # Inner lane: travel at inner_radius + half lane width
            target_r = geo.inner_radius + geo.lane_width / 2.0
        else:
            # Single lane: center of circulatory carriageway
            target_r = (geo.inner_radius + geo.outer_radius) / 2.0

        self._state.target_radius = target_r
        return 0.0  # offset within the lane (stay centered)

    def select_lane(self, target_exit: int) -> RoundaboutLane:
        """Select roundabout lane based on target exit.

        General European/UK convention:
        - 1st exit (left in UK, right in EU): outer lane
        - Straight ahead: outer lane
        - 3rd+ exit or U-turn: inner lane
        """
        if self._state.geometry is None:
            return RoundaboutLane.SINGLE

        if self._state.geometry.num_lanes == 1:
            return RoundaboutLane.SINGLE

        num_exits = self._state.geometry.num_exits

        if target_exit == 0:
            # First exit: outer lane
            return RoundaboutLane.OUTER
        elif target_exit <= num_exits // 2:
            # Straight or second exit: outer lane
            return RoundaboutLane.OUTER
        else:
            # Far exits: inner lane, then spiral out before exit
            return RoundaboutLane.INNER

    def _handle_not_in_roundabout(
        self, vehicle_state: VehicleState,
        detected: bool, distance: float
    ):
        """Handle state before roundabout is detected."""
        if detected and distance < self.APPROACH_DISTANCE:
            self._state.phase = RoundaboutPhase.APPROACHING
            self._state.distance_to_entry = distance
            self._state.lane = self.select_lane(self._state.target_exit_index)
            self._phase_timer = 0.0

    def _handle_approaching(
        self, vehicle_state: VehicleState, distance: float
    ):
        """Handle approach to roundabout."""
        self._state.distance_to_entry = distance

        if distance < self.ENTRY_DISTANCE:
            self._state.phase = RoundaboutPhase.ENTERING
            self._entry_pose = Pose2D(
                x=vehicle_state.pose.x,
                y=vehicle_state.pose.y,
                yaw=vehicle_state.pose.yaw,
            )
            self._state.current_angle = 0.0
            self._phase_timer = 0.0

    def _handle_entering(
        self, vehicle_state: VehicleState, lane_state: LaneState
    ):
        """Handle entry into the circulatory carriageway."""
        # Track angle traversed
        if self._state.geometry:
            self._state.current_angle = self._compute_angle_from_center(
                vehicle_state
            )

        # Compute entry curvature (tightening spiral)
        if self._state.geometry:
            entry_radius = self._state.geometry.outer_radius * 1.2
            self._state.target_radius = entry_radius
            self._state.target_curvature = 1.0 / entry_radius

            # Sign depends on driving side
            if self._state.driving_side == DrivingSide.LEFT:
                # UK: clockwise = negative curvature (right turn)
                self._state.target_curvature = -abs(self._state.target_curvature)
            else:
                # EU: counter-clockwise = positive curvature (left turn)
                self._state.target_curvature = abs(self._state.target_curvature)

        # Transition to circulating after entry deflection achieved
        if self._state.geometry:
            if abs(self._state.current_angle) > self._state.geometry.entry_deflection:
                self._state.phase = RoundaboutPhase.CIRCULATING
                self._phase_timer = 0.0

        # Fallback: time-based transition
        if self._phase_timer > 3.0:
            self._state.phase = RoundaboutPhase.CIRCULATING
            self._phase_timer = 0.0

    def _handle_circulating(
        self, vehicle_state: VehicleState, lane_state: LaneState
    ):
        """Handle circulation within the roundabout."""
        if self._state.geometry:
            self._state.current_angle = self._compute_angle_from_center(
                vehicle_state
            )

            # Set curvature for current lane
            self.get_lane_offset()
            self._state.target_curvature = 1.0 / self._state.target_radius

            # Sign
            if self._state.driving_side == DrivingSide.LEFT:
                self._state.target_curvature = -abs(self._state.target_curvature)
            else:
                self._state.target_curvature = abs(self._state.target_curvature)

            # Check if approaching target exit
            target_angle = self._get_exit_angle(self._state.target_exit_index)
            angle_to_exit = self._angular_distance(
                self._state.current_angle, target_angle
            )

            self._state.distance_to_exit = abs(angle_to_exit) * self._state.target_radius

            if abs(angle_to_exit) < self.EXIT_PREP_ANGLE:
                self._state.phase = RoundaboutPhase.EXITING
                self._phase_timer = 0.0

    def _handle_exiting(
        self, vehicle_state: VehicleState, lane_state: LaneState
    ):
        """Handle exit from the roundabout."""
        if self._state.geometry:
            # Increase radius (unwind spiral) during exit
            exit_radius = self._state.geometry.outer_radius * 1.3
            self._state.target_radius = exit_radius
            self._state.target_curvature = 1.0 / exit_radius

            if self._state.driving_side == DrivingSide.LEFT:
                self._state.target_curvature = -abs(self._state.target_curvature)
            else:
                self._state.target_curvature = abs(self._state.target_curvature)

        # Transition to departed based on curvature reduction
        if abs(lane_state.road_curvature) < 0.005:
            self._state.phase = RoundaboutPhase.DEPARTED
            self._phase_timer = 0.0

        # Fallback: time-based
        if self._phase_timer > 5.0:
            self._state.phase = RoundaboutPhase.DEPARTED
            self._phase_timer = 0.0

    def _handle_departed(self, vehicle_state: VehicleState):
        """Handle post-roundabout state."""
        # Return to normal after a brief settling period
        if self._phase_timer > 2.0:
            self._state.phase = RoundaboutPhase.NOT_IN_ROUNDABOUT
            self._state.geometry = None
            self._state.target_curvature = 0.0
            self._phase_timer = 0.0

    def _compute_angle_from_center(self, vehicle_state: VehicleState) -> float:
        """Compute the vehicle's angle relative to roundabout center."""
        if self._state.geometry is None:
            return 0.0

        dx = vehicle_state.pose.x - self._state.geometry.center_x
        dy = vehicle_state.pose.y - self._state.geometry.center_y
        return math.atan2(dy, dx)

    def _get_exit_angle(self, exit_index: int) -> float:
        """Get the angle of a specific exit."""
        if self._state.geometry and exit_index < len(self._state.geometry.exit_angles):
            return self._state.geometry.exit_angles[exit_index]
        # Default: evenly spaced exits
        num_exits = self._state.geometry.num_exits if self._state.geometry else 4
        return exit_index * (2 * math.pi / num_exits)

    def _angular_distance(self, current: float, target: float) -> float:
        """Compute signed angular distance considering circulation direction."""
        diff = normalize_angle(target - current)

        if self._state.driving_side == DrivingSide.LEFT:
            # Clockwise: negative angular progress
            if diff > 0:
                diff -= 2 * math.pi
        else:
            # Counter-clockwise: positive angular progress
            if diff < 0:
                diff += 2 * math.pi

        return diff

    def _update_speed_limit(self):
        """Set speed limit based on roundabout geometry."""
        if self._state.geometry is None:
            self._state.speed_limit = self.SMALL_ROUNDABOUT_SPEED
            return

        geo = self._state.geometry

        if geo.is_mini:
            self._state.speed_limit = self.MINI_ROUNDABOUT_SPEED
        elif geo.outer_radius < 20:
            self._state.speed_limit = self.SMALL_ROUNDABOUT_SPEED
        else:
            self._state.speed_limit = self.LARGE_ROUNDABOUT_SPEED

        # During approach, scale between approach speed and circulatory speed
        if self._state.phase == RoundaboutPhase.APPROACHING:
            if self._state.distance_to_entry > 0:
                blend = min(1.0, self._state.distance_to_entry / self.APPROACH_DISTANCE)
                approach_speed = self._state.speed_limit * 1.5
                self._state.speed_limit = (
                    self._state.speed_limit * (1 - blend)
                    + approach_speed * blend
                )
