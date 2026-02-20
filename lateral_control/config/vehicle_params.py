"""
Vehicle parameters for lateral control.
"""

from dataclasses import dataclass, field
import math


@dataclass
class VehicleParams:
    """Vehicle physical and dynamic parameters."""

    # Geometry
    wheelbase: float = 2.7            # m, distance between front and rear axles
    track_width: float = 1.55         # m, distance between left and right wheels
    vehicle_width: float = 1.85       # m, total vehicle width including mirrors ~2.1m
    vehicle_width_with_mirrors: float = 2.10  # m
    front_overhang: float = 0.9       # m
    rear_overhang: float = 1.0        # m
    cg_to_front: float = 1.2          # m, CG to front axle
    cg_to_rear: float = 1.5          # m, CG to rear axle

    # Steering
    max_steering_angle: float = math.radians(540)   # rad, max steering wheel angle
    steering_ratio: float = 15.0       # steering wheel angle / road wheel angle
    max_road_wheel_angle: float = math.radians(36)  # rad
    max_steering_rate: float = math.radians(600)     # rad/s, max steering wheel rate
    steering_dead_zone: float = math.radians(2)      # rad

    # Dynamics
    mass: float = 1500.0              # kg
    yaw_inertia: float = 2500.0       # kg*m^2
    front_cornering_stiffness: float = 80000.0   # N/rad
    rear_cornering_stiffness: float = 85000.0    # N/rad

    # Limits
    max_lateral_accel: float = 3.0    # m/s^2, comfort limit for L2+
    max_lateral_jerk: float = 5.0     # m/s^3
    min_turn_radius: float = 5.0      # m

    @property
    def max_road_wheel_angle_computed(self) -> float:
        return self.max_steering_angle / self.steering_ratio

    def min_turn_radius_at_speed(self, speed: float) -> float:
        """Minimum turn radius considering understeer at speed."""
        if speed < 0.1:
            return self.wheelbase / math.tan(self.max_road_wheel_angle)
        understeer_gradient = (
            self.mass * (self.cg_to_rear / (self.wheelbase * self.front_cornering_stiffness)
                         - self.cg_to_front / (self.wheelbase * self.rear_cornering_stiffness))
        )
        return self.wheelbase / math.tan(self.max_road_wheel_angle) + understeer_gradient * speed ** 2


@dataclass
class ControlTuning:
    """Lateral controller tuning parameters."""

    # Stanley controller gains
    stanley_k: float = 0.8            # cross-track error gain
    stanley_k_soft: float = 1.0       # softening constant (m/s)
    stanley_k_heading: float = 1.0    # heading error gain

    # PID gains for steering angle rate
    pid_kp: float = 1.2
    pid_ki: float = 0.05
    pid_kd: float = 0.15
    pid_integral_limit: float = math.radians(5)  # anti-windup

    # Speed-dependent gain scheduling
    low_speed_threshold: float = 5.0   # m/s (~18 km/h)
    high_speed_threshold: float = 30.0  # m/s (~108 km/h)

    # Low-speed gains (parking, roundabout entry)
    low_speed_stanley_k: float = 1.5
    low_speed_pid_kp: float = 2.0

    # High-speed gains (motorway)
    high_speed_stanley_k: float = 0.4
    high_speed_pid_kp: float = 0.6

    # Filtering
    steering_filter_cutoff: float = 2.0  # Hz, low-pass filter cutoff
    lateral_error_filter_cutoff: float = 5.0  # Hz

    def get_speed_scheduled_gains(self, speed: float) -> dict:
        """Interpolate gains based on vehicle speed."""
        if speed <= self.low_speed_threshold:
            ratio = 0.0
        elif speed >= self.high_speed_threshold:
            ratio = 1.0
        else:
            ratio = ((speed - self.low_speed_threshold)
                     / (self.high_speed_threshold - self.low_speed_threshold))

        return {
            "stanley_k": self.low_speed_stanley_k + ratio * (self.high_speed_stanley_k - self.low_speed_stanley_k),
            "pid_kp": self.low_speed_pid_kp + ratio * (self.high_speed_pid_kp - self.low_speed_pid_kp),
            "pid_ki": self.pid_ki,
            "pid_kd": self.pid_kd,
        }
