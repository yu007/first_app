"""
Core lateral controller combining Stanley + PID with speed-dependent gain scheduling.
Supports feedforward curvature compensation and narrow-road adaptation.
"""

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

from ..config.vehicle_params import VehicleParams, ControlTuning
from ..config.road_params import RoadProfile, RoadType, DrivingSide
from ..utils.coordinate_transform import (
    VehicleState, LaneState, normalize_angle, curvature_to_steering,
)
from ..utils.filters import LowPassFilter, RateLimiter, DerivativeEstimator


class ControllerMode(Enum):
    LANE_CENTERING = auto()   # Normal L2+ lane centering
    LDW_ASSIST = auto()       # Gentle correction during lane departure
    NARROW_ROAD = auto()      # Tight lane-keeping for narrow roads
    ROUNDABOUT = auto()       # Roundabout-specific control
    DEGRADED = auto()         # Low confidence, reduced authority


@dataclass
class ControlOutput:
    """Output of the lateral controller."""
    steering_wheel_angle: float = 0.0    # rad, steering wheel angle command
    steering_wheel_rate: float = 0.0     # rad/s
    steering_torque: float = 0.0         # Nm, for torque-overlay mode
    mode: ControllerMode = ControllerMode.LANE_CENTERING
    is_active: bool = True
    lateral_error: float = 0.0           # m, for diagnostics
    heading_error: float = 0.0           # rad, for diagnostics
    feedforward_steer: float = 0.0       # rad
    feedback_steer: float = 0.0          # rad


class LateralController:
    """
    Combined Stanley + PID lateral controller with:
    - Speed-dependent gain scheduling
    - Feedforward curvature compensation
    - Narrow road adaptation
    - Roundabout mode
    - Steering rate and angle limiting
    """

    def __init__(
        self,
        vehicle: VehicleParams,
        tuning: ControlTuning,
        dt: float = 0.01,  # 100 Hz control loop
    ):
        self._vehicle = vehicle
        self._tuning = tuning
        self._dt = dt
        self._mode = ControllerMode.LANE_CENTERING

        # PID state
        self._integral_error: float = 0.0
        self._prev_error: float = 0.0

        # Filters
        self._steer_filter = LowPassFilter(tuning.steering_filter_cutoff, dt)
        self._error_filter = LowPassFilter(tuning.lateral_error_filter_cutoff, dt)
        self._steer_rate_limiter = RateLimiter(vehicle.max_steering_rate, dt)
        self._curvature_deriv = DerivativeEstimator(dt, filter_cutoff_hz=3.0)

        # Previous output for rate computation
        self._prev_steering: float = 0.0

        # Narrow road state
        self._narrow_road_active: bool = False
        self._lane_offset_bias: float = 0.0  # m, offset from center for narrow roads

    @property
    def mode(self) -> ControllerMode:
        return self._mode

    @mode.setter
    def mode(self, value: ControllerMode):
        if value != self._mode:
            # Reset integral on mode change to prevent windup
            self._integral_error = 0.0
        self._mode = value

    def reset(self):
        """Reset controller state."""
        self._integral_error = 0.0
        self._prev_error = 0.0
        self._prev_steering = 0.0
        self._steer_filter.reset()
        self._error_filter.reset()
        self._steer_rate_limiter.reset()
        self._curvature_deriv.reset()
        self._narrow_road_active = False
        self._lane_offset_bias = 0.0

    def update(
        self,
        vehicle_state: VehicleState,
        lane_state: LaneState,
        road_profile: RoadProfile,
        target_offset: float = 0.0,  # m, desired offset from lane center
    ) -> ControlOutput:
        """
        Compute steering command.

        Args:
            vehicle_state: Current vehicle state
            lane_state: Lane-relative measurements
            road_profile: Active road profile
            target_offset: Desired lateral offset from lane center (positive = left)

        Returns:
            ControlOutput with steering commands and diagnostics.
        """
        output = ControlOutput()
        output.mode = self._mode

        speed = max(vehicle_state.speed, 0.5)  # avoid division by zero

        # Check if we have sufficient lane detection confidence
        min_confidence = self._get_min_confidence_threshold()
        lane_confidence = max(lane_state.left_line_confidence,
                              lane_state.right_line_confidence)
        if lane_confidence < min_confidence:
            output.is_active = False
            output.mode = ControllerMode.DEGRADED
            output.steering_wheel_angle = self._prev_steering
            return output

        # Get speed-scheduled gains
        gains = self._tuning.get_speed_scheduled_gains(speed)

        # Apply mode-specific gain adjustments
        gains = self._apply_mode_gains(gains, road_profile)

        # Compute lateral error (with offset and filtering)
        raw_lateral_error = lane_state.lateral_offset - target_offset - self._lane_offset_bias
        lateral_error = self._error_filter.update(raw_lateral_error)
        heading_error = normalize_angle(lane_state.heading_error)

        # === Feedforward: curvature compensation ===
        feedforward_steer = self._compute_feedforward(
            lane_state.road_curvature, lane_state.curvature_rate, speed
        )

        # === Feedback: Stanley + PID ===
        feedback_steer = self._compute_feedback(
            lateral_error, heading_error, speed, gains
        )

        # === Combine ===
        total_road_wheel_angle = feedforward_steer + feedback_steer

        # Apply narrow-road tightening
        if self._mode == ControllerMode.NARROW_ROAD:
            total_road_wheel_angle = self._apply_narrow_road_limits(
                total_road_wheel_angle, lane_state, road_profile
            )

        # Clamp road wheel angle
        total_road_wheel_angle = max(
            -self._vehicle.max_road_wheel_angle,
            min(self._vehicle.max_road_wheel_angle, total_road_wheel_angle)
        )

        # Convert to steering wheel angle
        steering_wheel_angle = total_road_wheel_angle * self._vehicle.steering_ratio

        # Apply rate limiting and filtering
        steering_wheel_angle = self._steer_rate_limiter.update(steering_wheel_angle)
        steering_wheel_angle = self._steer_filter.update(steering_wheel_angle)

        # Lateral acceleration check
        if speed > 1.0:
            lateral_accel = speed * speed * abs(
                math.tan(total_road_wheel_angle) / self._vehicle.wheelbase
            )
            max_lat_accel = self._get_max_lateral_accel()
            if lateral_accel > max_lat_accel:
                scale = max_lat_accel / lateral_accel
                steering_wheel_angle *= scale

        # Compute rate for output
        steering_rate = (steering_wheel_angle - self._prev_steering) / self._dt
        self._prev_steering = steering_wheel_angle

        # Fill output
        output.steering_wheel_angle = steering_wheel_angle
        output.steering_wheel_rate = steering_rate
        output.steering_torque = self._angle_to_torque(steering_wheel_angle, speed)
        output.lateral_error = lateral_error
        output.heading_error = heading_error
        output.feedforward_steer = feedforward_steer * self._vehicle.steering_ratio
        output.feedback_steer = feedback_steer * self._vehicle.steering_ratio
        output.is_active = True

        return output

    def set_narrow_road_offset(self, offset: float):
        """Set a lane offset bias for narrow roads (e.g., move right for oncoming traffic)."""
        self._lane_offset_bias = offset

    def _compute_feedforward(
        self, curvature: float, curvature_rate: float, speed: float
    ) -> float:
        """Feedforward steering from road curvature."""
        # Basic Ackermann feedforward
        ff_steer = curvature_to_steering(curvature, self._vehicle.wheelbase, speed)

        # Anticipatory curvature rate feedforward
        curvature_deriv = self._curvature_deriv.update(curvature)
        lookahead_time = 0.5  # seconds
        anticipated_curvature = curvature + curvature_deriv * lookahead_time * speed
        ff_anticipated = curvature_to_steering(
            anticipated_curvature, self._vehicle.wheelbase, speed
        )

        # Blend: 70% current, 30% anticipated
        return 0.7 * ff_steer + 0.3 * ff_anticipated

    def _compute_feedback(
        self,
        lateral_error: float,
        heading_error: float,
        speed: float,
        gains: dict,
    ) -> float:
        """Stanley + PID feedback controller."""
        stanley_k = gains["stanley_k"]
        k_soft = self._tuning.stanley_k_soft

        # Stanley cross-track term: atan(k * e / (v + k_soft))
        cross_track_steer = math.atan2(
            stanley_k * lateral_error,
            speed + k_soft
        )

        # Stanley heading term
        heading_steer = self._tuning.stanley_k_heading * heading_error

        # Combined Stanley
        stanley_steer = heading_steer + cross_track_steer

        # PID on the combined error for fine-tuning
        error = lateral_error
        self._integral_error += error * self._dt
        self._integral_error = max(
            -self._tuning.pid_integral_limit,
            min(self._tuning.pid_integral_limit, self._integral_error)
        )
        derivative_error = (error - self._prev_error) / self._dt
        self._prev_error = error

        pid_correction = (
            gains["pid_kp"] * error
            + gains["pid_ki"] * self._integral_error
            + gains["pid_kd"] * derivative_error
        )

        # Scale PID contribution relative to Stanley
        pid_weight = 0.3
        return stanley_steer + pid_weight * pid_correction

    def _apply_mode_gains(self, gains: dict, road_profile: RoadProfile) -> dict:
        """Adjust gains based on current controller mode."""
        if self._mode == ControllerMode.NARROW_ROAD:
            # Tighter tracking on narrow roads
            gains["stanley_k"] *= 1.3
            gains["pid_kp"] *= 1.2
        elif self._mode == ControllerMode.ROUNDABOUT:
            # Higher gain for tight curvature tracking
            gains["stanley_k"] *= 1.4
            gains["pid_kp"] *= 1.5
            gains["pid_ki"] *= 0.5  # reduce integral for transient maneuvers
        elif self._mode == ControllerMode.LDW_ASSIST:
            # Gentle correction
            gains["stanley_k"] *= 0.6
            gains["pid_kp"] *= 0.5
        elif self._mode == ControllerMode.DEGRADED:
            # Minimal authority
            gains["stanley_k"] *= 0.3
            gains["pid_kp"] *= 0.2
            gains["pid_ki"] = 0.0
        return gains

    def _apply_narrow_road_limits(
        self,
        steering: float,
        lane_state: LaneState,
        road_profile: RoadProfile,
    ) -> float:
        """Apply additional constraints for narrow road driving."""
        half_vehicle = self._vehicle.vehicle_width / 2.0
        safety_margin = 0.15  # m, minimum clearance to lane edge

        # Check proximity to lane edges
        left_clearance = lane_state.left_line_dist - half_vehicle
        right_clearance = lane_state.right_line_dist - half_vehicle

        # If too close to an edge, bias steering away
        if left_clearance < safety_margin:
            # Steer right (negative for right-hand turn)
            correction = 0.5 * (safety_margin - left_clearance)
            steering -= correction
        elif right_clearance < safety_margin:
            # Steer left
            correction = 0.5 * (safety_margin - right_clearance)
            steering += correction

        return steering

    def _get_min_confidence_threshold(self) -> float:
        """Get minimum lane detection confidence for the current mode."""
        if self._mode == ControllerMode.ROUNDABOUT:
            return 0.3  # lower threshold, rely more on map/path
        if self._mode == ControllerMode.NARROW_ROAD:
            return 0.4  # often degraded markings
        return 0.5  # normal operation

    def _get_max_lateral_accel(self) -> float:
        """Get max lateral acceleration for comfort/safety."""
        if self._mode == ControllerMode.ROUNDABOUT:
            return 2.5  # m/s^2, slightly lower for passenger comfort
        if self._mode == ControllerMode.LDW_ASSIST:
            return 1.5  # gentle intervention
        return self._vehicle.max_lateral_accel

    def _angle_to_torque(self, steering_wheel_angle: float, speed: float) -> float:
        """Convert steering angle command to assist torque (simplified model).

        In production, this would use the EPS (Electric Power Steering) model.
        """
        # Simple proportional model with speed-dependent gain
        base_torque_gain = 2.0  # Nm/rad
        speed_factor = 1.0 + 0.05 * speed  # more torque needed at higher speed
        return base_torque_gain * speed_factor * steering_wheel_angle
