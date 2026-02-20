"""
Coordinate transformation utilities for lateral control.
Handles conversions between vehicle frame, road frame, and global frame.
"""

import math
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Pose2D:
    """2D pose in global frame."""
    x: float = 0.0       # m
    y: float = 0.0       # m
    yaw: float = 0.0     # rad, heading angle (0 = east, positive CCW)


@dataclass
class VehicleState:
    """Complete vehicle state for lateral control."""
    pose: Pose2D                    # global position and heading
    speed: float = 0.0              # m/s, longitudinal speed
    yaw_rate: float = 0.0           # rad/s
    steering_angle: float = 0.0     # rad, road wheel angle
    lateral_accel: float = 0.0      # m/s^2
    slip_angle: float = 0.0         # rad, vehicle body slip angle


@dataclass
class LaneState:
    """Lane-relative state of the vehicle."""
    lateral_offset: float = 0.0     # m, positive = left of lane center
    heading_error: float = 0.0      # rad, positive = vehicle heading left of lane
    road_curvature: float = 0.0     # 1/m, positive = curving left
    lane_width: float = 3.5         # m, detected lane width
    left_line_dist: float = 1.75    # m, distance to left lane marking
    right_line_dist: float = 1.75   # m, distance to right lane marking
    left_line_confidence: float = 0.0   # [0, 1]
    right_line_confidence: float = 0.0  # [0, 1]
    curvature_rate: float = 0.0     # 1/m^2, rate of change of curvature


def normalize_angle(angle: float) -> float:
    """Normalize angle to [-pi, pi]."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def global_to_vehicle(
    global_x: float, global_y: float,
    vehicle_x: float, vehicle_y: float, vehicle_yaw: float
) -> Tuple[float, float]:
    """Transform a global point to vehicle coordinate frame.

    Vehicle frame: x = forward, y = left.
    """
    dx = global_x - vehicle_x
    dy = global_y - vehicle_y
    cos_yaw = math.cos(vehicle_yaw)
    sin_yaw = math.sin(vehicle_yaw)
    local_x = dx * cos_yaw + dy * sin_yaw
    local_y = -dx * sin_yaw + dy * cos_yaw
    return local_x, local_y


def vehicle_to_global(
    local_x: float, local_y: float,
    vehicle_x: float, vehicle_y: float, vehicle_yaw: float
) -> Tuple[float, float]:
    """Transform a vehicle-frame point to global coordinate frame."""
    cos_yaw = math.cos(vehicle_yaw)
    sin_yaw = math.sin(vehicle_yaw)
    global_x = vehicle_x + local_x * cos_yaw - local_y * sin_yaw
    global_y = vehicle_y + local_x * sin_yaw + local_y * cos_yaw
    return global_x, global_y


def compute_cross_track_error(
    vehicle_state: VehicleState,
    path_x: list, path_y: list, path_yaw: list
) -> Tuple[float, float, int]:
    """Compute cross-track error and heading error to nearest path point.

    Returns:
        (cross_track_error, heading_error, nearest_index)
        cross_track_error: positive = vehicle is to the left of path
        heading_error: positive = vehicle heading left of path tangent
    """
    min_dist_sq = float("inf")
    nearest_idx = 0

    vx = vehicle_state.pose.x
    vy = vehicle_state.pose.y

    for i in range(len(path_x)):
        dx = path_x[i] - vx
        dy = path_y[i] - vy
        dist_sq = dx * dx + dy * dy
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
            nearest_idx = i

    # Cross-track error (signed)
    dx = vehicle_state.pose.x - path_x[nearest_idx]
    dy = vehicle_state.pose.y - path_y[nearest_idx]
    path_heading = path_yaw[nearest_idx]

    # Positive cross-track = vehicle is to the left of the path
    cross_track = -dx * math.sin(path_heading) + dy * math.cos(path_heading)

    # Heading error
    heading_error = normalize_angle(vehicle_state.pose.yaw - path_heading)

    return cross_track, heading_error, nearest_idx


def curvature_to_steering(curvature: float, wheelbase: float, speed: float = 0.0) -> float:
    """Convert path curvature to front wheel steering angle.

    Uses kinematic bicycle model (Ackermann approximation).
    """
    steering = math.atan(curvature * wheelbase)
    return steering
