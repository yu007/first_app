"""
Main integration module for L2+ Lateral Control System.
Combines lateral controller, LDW, narrow road handling, and roundabout control.
"""

import math
from dataclasses import dataclass
from typing import Optional

from .config.vehicle_params import VehicleParams, ControlTuning
from .config.road_params import (
    RoadProfile, RoadType, DrivingSide, CountryProfile,
    get_road_profile, EU_MOTORWAY, UK_MOTORWAY,
)
from .utils.coordinate_transform import VehicleState, LaneState, Pose2D
from .core.lateral_controller import (
    LateralController, ControllerMode, ControlOutput,
)
from .ldw.departure_warning import LaneDeportureWarning, LDWConfig
from .ldw.departure_types import (
    DepartureEvent, DepartureSeverity, WarningType,
)
from .scenarios.narrow_road import NarrowRoadHandler, NarrowRoadState
from .scenarios.roundabout import (
    RoundaboutController, RoundaboutGeometry, RoundaboutState, RoundaboutPhase,
)
from .scenarios.road_type_detector import RoadTypeDetector, RoadClassification


@dataclass
class SystemOutput:
    """Complete output of the lateral control system."""
    # Steering command
    control: ControlOutput = None
    # LDW status
    departure_event: DepartureEvent = None
    # Scenario states
    narrow_road: NarrowRoadState = None
    roundabout: RoundaboutState = None
    road_classification: RoadClassification = None
    # System status
    controller_mode: ControllerMode = ControllerMode.LANE_CENTERING
    speed_recommendation: float = float("inf")  # m/s
    system_active: bool = True

    def __post_init__(self):
        if self.control is None:
            self.control = ControlOutput()
        if self.departure_event is None:
            self.departure_event = DepartureEvent()
        if self.narrow_road is None:
            self.narrow_road = NarrowRoadState()
        if self.roundabout is None:
            self.roundabout = RoundaboutState()
        if self.road_classification is None:
            self.road_classification = RoadClassification()


class LateralControlSystem:
    """
    L2+ Lateral Control System integrating:

    1. **Core Lateral Controller** (Stanley + PID)
       - Speed-dependent gain scheduling
       - Feedforward curvature compensation
       - Steering rate and comfort limiting

    2. **Lane Departure Warning (LDW)**
       - TLC-based detection
       - Multi-level warnings (visual, haptic, audible, corrective)
       - Euro NCAP compliant

    3. **Narrow Road Handling**
       - EU and UK road profiles
       - Nearside offset strategy
       - Oncoming traffic adaptation
       - Single-track road support

    4. **Roundabout Control**
       - UK clockwise / EU counter-clockwise
       - Phase-based state machine (approach, enter, circulate, exit)
       - Lane selection and curvature tracking
       - Mini-roundabout support

    Usage:
        system = LateralControlSystem(country=CountryProfile.UK)

        # In control loop (100 Hz):
        output = system.update(
            vehicle_state=vehicle_state,
            lane_state=lane_state,
        )
        apply_steering(output.control.steering_wheel_angle)
    """

    def __init__(
        self,
        vehicle: Optional[VehicleParams] = None,
        tuning: Optional[ControlTuning] = None,
        ldw_config: Optional[LDWConfig] = None,
        country: CountryProfile = CountryProfile.GENERIC_EU,
        dt: float = 0.01,
    ):
        self._vehicle = vehicle or VehicleParams()
        self._tuning = tuning or ControlTuning()
        self._country = country
        self._dt = dt

        # Sub-systems
        self._controller = LateralController(self._vehicle, self._tuning, dt)
        self._ldw = LaneDeportureWarning(self._vehicle, ldw_config, dt)
        self._narrow_road = NarrowRoadHandler(self._vehicle, dt)
        self._roundabout = RoundaboutController(self._vehicle, dt)
        self._road_detector = RoadTypeDetector(dt)

        # Active road profile
        self._road_profile: RoadProfile = get_road_profile(
            country, RoadType.SINGLE_CARRIAGEWAY
        )

    @property
    def controller_mode(self) -> ControllerMode:
        return self._controller.mode

    def update(
        self,
        vehicle_state: VehicleState,
        lane_state: LaneState,
        # Turn signals
        turn_signal_left: bool = False,
        turn_signal_right: bool = False,
        driver_override: bool = False,
        # Roundabout inputs (from map/perception)
        roundabout_detected: bool = False,
        roundabout_geometry: Optional[RoundaboutGeometry] = None,
        roundabout_target_exit: int = 0,
        distance_to_roundabout: float = float("inf"),
        # Narrow road inputs
        oncoming_detected: bool = False,
        oncoming_distance: float = float("inf"),
        obstacle_left: Optional[float] = None,
        obstacle_right: Optional[float] = None,
        # Lane marking info
        has_center_line: bool = True,
        has_edge_lines: bool = True,
    ) -> SystemOutput:
        """
        Run one control cycle.

        This is the main entry point called at the control loop rate (typically 100 Hz).
        """
        output = SystemOutput()

        # 1. Classify road type
        road_class = self._road_detector.update(
            vehicle_state, lane_state, has_center_line, has_edge_lines
        )
        output.road_classification = road_class

        # Update road profile based on classification
        try:
            self._road_profile = get_road_profile(
                self._country, road_class.road_type
            )
        except ValueError:
            pass  # keep previous profile

        # 2. Update roundabout state
        roundabout_state = self._roundabout.update(
            vehicle_state=vehicle_state,
            lane_state=lane_state,
            road_profile=self._road_profile,
            roundabout_geometry=roundabout_geometry,
            target_exit=roundabout_target_exit,
            roundabout_detected=roundabout_detected,
            distance_to_roundabout=distance_to_roundabout,
        )
        output.roundabout = roundabout_state

        # 3. Update narrow road state
        narrow_state = self._narrow_road.update(
            vehicle_state=vehicle_state,
            lane_state=lane_state,
            road_profile=self._road_profile,
            oncoming_detected=oncoming_detected,
            oncoming_distance=oncoming_distance,
            obstacle_left=obstacle_left,
            obstacle_right=obstacle_right,
        )
        output.narrow_road = narrow_state

        # 4. Determine controller mode (priority: roundabout > narrow > normal)
        roundabout_mode = self._roundabout.get_controller_mode()
        narrow_mode = self._narrow_road.get_controller_mode()

        if roundabout_mode == ControllerMode.ROUNDABOUT:
            self._controller.mode = ControllerMode.ROUNDABOUT
        elif narrow_mode == ControllerMode.NARROW_ROAD:
            self._controller.mode = ControllerMode.NARROW_ROAD
        else:
            self._controller.mode = ControllerMode.LANE_CENTERING

        # 5. Update LDW
        departure_event = self._ldw.update(
            vehicle_state=vehicle_state,
            lane_state=lane_state,
            road_profile=self._road_profile,
            turn_signal_left=turn_signal_left,
            turn_signal_right=turn_signal_right,
            driver_override=driver_override,
        )
        output.departure_event = departure_event

        # If LDW requests corrective steering, switch mode
        if (departure_event.warning == WarningType.CORRECTIVE_STEER
                and self._controller.mode == ControllerMode.LANE_CENTERING):
            self._controller.mode = ControllerMode.LDW_ASSIST

        # 6. Compute target lateral offset
        target_offset = 0.0
        if self._controller.mode == ControllerMode.ROUNDABOUT:
            target_offset = self._roundabout.get_lane_offset()
        elif self._controller.mode == ControllerMode.NARROW_ROAD:
            target_offset = narrow_state.target_offset
            self._controller.set_narrow_road_offset(0.0)  # offset via target
        else:
            self._controller.set_narrow_road_offset(0.0)

        # 7. Override lane curvature for roundabout if available
        effective_lane_state = lane_state
        if (self._controller.mode == ControllerMode.ROUNDABOUT
                and roundabout_state.target_curvature != 0.0):
            # Blend map-based curvature with detected curvature
            effective_lane_state = LaneState(
                lateral_offset=lane_state.lateral_offset,
                heading_error=lane_state.heading_error,
                road_curvature=roundabout_state.target_curvature,
                lane_width=lane_state.lane_width,
                left_line_dist=lane_state.left_line_dist,
                right_line_dist=lane_state.right_line_dist,
                left_line_confidence=lane_state.left_line_confidence,
                right_line_confidence=lane_state.right_line_confidence,
                curvature_rate=lane_state.curvature_rate,
            )

        # 8. Run lateral controller
        control = self._controller.update(
            vehicle_state=vehicle_state,
            lane_state=effective_lane_state,
            road_profile=self._road_profile,
            target_offset=target_offset,
        )
        output.control = control
        output.controller_mode = self._controller.mode

        # 9. Speed recommendation
        speed_recs = []
        if narrow_state.is_narrow:
            speed_recs.append(narrow_state.speed_recommendation)
        if roundabout_state.phase != RoundaboutPhase.NOT_IN_ROUNDABOUT:
            speed_recs.append(roundabout_state.speed_limit)
        speed_recs.append(self._road_profile.speed_limit)
        output.speed_recommendation = min(speed_recs)

        output.system_active = control.is_active

        return output

    def reset(self):
        """Reset all sub-systems."""
        self._controller.reset()

    def set_country(self, country: CountryProfile):
        """Change country profile at runtime (e.g., cross-border driving)."""
        self._country = country
        try:
            self._road_profile = get_road_profile(
                country, self._road_detector.classification.road_type
            )
        except ValueError:
            pass


# ============================================================
# Demo / Simulation
# ============================================================

def run_demo():
    """Demonstrate the lateral control system with a simulated scenario."""
    print("=" * 70)
    print("L2+ Lateral Control System - Demo")
    print("=" * 70)

    # --- Scenario 1: UK narrow B-road ---
    print("\n--- Scenario 1: UK Narrow B-Road ---")
    system = LateralControlSystem(country=CountryProfile.UK, dt=0.01)

    vehicle = VehicleState(
        pose=Pose2D(x=0, y=0, yaw=0),
        speed=15.0,  # ~54 km/h
        yaw_rate=0.0,
        steering_angle=0.0,
    )
    lane = LaneState(
        lateral_offset=0.1,       # slightly left of center
        heading_error=0.02,       # small heading error
        road_curvature=0.005,     # gentle curve
        lane_width=2.8,           # narrow!
        left_line_dist=1.5,
        right_line_dist=1.3,
        left_line_confidence=0.7,
        right_line_confidence=0.6,
    )

    output = system.update(
        vehicle_state=vehicle,
        lane_state=lane,
        has_center_line=False,
        has_edge_lines=False,
    )

    print(f"  Controller mode: {output.controller_mode.name}")
    print(f"  Road type: {output.road_classification.road_type.name}")
    print(f"  Is narrow: {output.narrow_road.is_narrow}")
    print(f"  Strategy: {output.narrow_road.strategy.name}")
    print(f"  Target offset: {output.narrow_road.target_offset:.3f} m")
    print(f"  Steering wheel: {math.degrees(output.control.steering_wheel_angle):.1f} deg")
    print(f"  Speed recommendation: {output.speed_recommendation * 3.6:.0f} km/h")

    # --- Scenario 2: EU roundabout ---
    print("\n--- Scenario 2: EU Roundabout Entry ---")
    system2 = LateralControlSystem(country=CountryProfile.GENERIC_EU, dt=0.01)

    vehicle2 = VehicleState(
        pose=Pose2D(x=0, y=-25, yaw=math.pi / 2),
        speed=8.0,  # ~29 km/h
    )
    lane2 = LaneState(
        lateral_offset=0.0,
        heading_error=0.0,
        road_curvature=0.001,
        lane_width=3.5,
        left_line_dist=1.75,
        right_line_dist=1.75,
        left_line_confidence=0.8,
        right_line_confidence=0.8,
    )

    roundabout_geo = RoundaboutGeometry(
        center_x=0, center_y=0,
        inner_radius=8, outer_radius=16,
        num_exits=4, num_lanes=2,
    )

    output2 = system2.update(
        vehicle_state=vehicle2,
        lane_state=lane2,
        roundabout_detected=True,
        roundabout_geometry=roundabout_geo,
        roundabout_target_exit=1,  # second exit (straight)
        distance_to_roundabout=25.0,
    )

    print(f"  Controller mode: {output2.controller_mode.name}")
    print(f"  Roundabout phase: {output2.roundabout.phase.name}")
    print(f"  Target curvature: {output2.roundabout.target_curvature:.4f} 1/m")
    print(f"  Steering wheel: {math.degrees(output2.control.steering_wheel_angle):.1f} deg")
    print(f"  Speed recommendation: {output2.speed_recommendation * 3.6:.0f} km/h")

    # --- Scenario 3: LDW on motorway ---
    print("\n--- Scenario 3: LDW on UK Motorway ---")
    system3 = LateralControlSystem(country=CountryProfile.UK, dt=0.01)

    vehicle3 = VehicleState(
        pose=Pose2D(x=0, y=0, yaw=0),
        speed=30.0,  # ~108 km/h
    )
    lane3 = LaneState(
        lateral_offset=1.2,       # drifting significantly left
        heading_error=0.03,       # heading toward left edge
        road_curvature=0.0,
        lane_width=3.65,
        left_line_dist=0.6,       # close to left marking
        right_line_dist=3.05,
        left_line_confidence=0.9,
        right_line_confidence=0.9,
    )

    output3 = system3.update(
        vehicle_state=vehicle3,
        lane_state=lane3,
        has_center_line=True,
        has_edge_lines=True,
    )

    print(f"  Controller mode: {output3.controller_mode.name}")
    print(f"  LDW severity: {output3.departure_event.severity.name}")
    print(f"  LDW warning: {output3.departure_event.warning.name}")
    print(f"  LDW direction: {output3.departure_event.direction.name}")
    print(f"  TLC: {output3.departure_event.time_to_line_crossing:.2f} s")
    print(f"  Steering wheel: {math.degrees(output3.control.steering_wheel_angle):.1f} deg")

    # --- Scenario 4: UK mini-roundabout ---
    print("\n--- Scenario 4: UK Mini-Roundabout ---")
    system4 = LateralControlSystem(country=CountryProfile.UK, dt=0.01)

    vehicle4 = VehicleState(
        pose=Pose2D(x=0, y=5, yaw=-math.pi / 2),
        speed=5.0,  # ~18 km/h
    )
    lane4 = LaneState(
        lateral_offset=0.0,
        heading_error=0.0,
        road_curvature=-0.05,   # tight right turn (UK clockwise)
        lane_width=3.0,
        left_line_dist=1.5,
        right_line_dist=1.5,
        left_line_confidence=0.5,
        right_line_confidence=0.6,
    )

    mini_geo = RoundaboutGeometry(
        center_x=0, center_y=0,
        inner_radius=2, outer_radius=6,
        num_exits=3, num_lanes=1,
        is_mini=True,
        exit_angles=[0, 2 * math.pi / 3, 4 * math.pi / 3],
    )

    output4 = system4.update(
        vehicle_state=vehicle4,
        lane_state=lane4,
        roundabout_detected=True,
        roundabout_geometry=mini_geo,
        roundabout_target_exit=1,
        distance_to_roundabout=5.0,
    )

    print(f"  Controller mode: {output4.controller_mode.name}")
    print(f"  Roundabout phase: {output4.roundabout.phase.name}")
    print(f"  Speed limit: {output4.roundabout.speed_limit * 3.6:.0f} km/h")
    print(f"  Steering wheel: {math.degrees(output4.control.steering_wheel_angle):.1f} deg")

    print("\n" + "=" * 70)
    print("Demo complete.")


if __name__ == "__main__":
    run_demo()
