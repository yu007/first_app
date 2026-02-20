"""
Road type detection and classification.
Uses lane measurements and vehicle state to classify the current road type.
"""

import math
from dataclasses import dataclass
from typing import Optional

from ..config.road_params import (
    RoadType, RoadProfile, CountryProfile, DrivingSide,
    get_road_profile,
)
from ..utils.coordinate_transform import VehicleState, LaneState
from ..utils.filters import MovingAverage


@dataclass
class RoadClassification:
    """Result of road type classification."""
    road_type: RoadType = RoadType.SINGLE_CARRIAGEWAY
    confidence: float = 0.0
    is_narrow: bool = False
    detected_lane_width: float = 3.5
    detected_curvature: float = 0.0
    is_roundabout_likely: bool = False


class RoadTypeDetector:
    """
    Classifies current road type based on:
    - Lane width measurements
    - Curvature patterns
    - Speed
    - Lane marking type/presence
    """

    # Curvature thresholds
    ROUNDABOUT_CURVATURE = 0.015     # 1/m, sustained curvature suggesting roundabout
    MOTORWAY_MAX_CURVATURE = 0.005   # 1/m

    # Lane width thresholds
    MOTORWAY_MIN_WIDTH = 3.4         # m
    NARROW_ROAD_MAX_WIDTH = 3.0      # m

    # Speed thresholds
    MOTORWAY_MIN_SPEED = 25.0        # m/s (~90 km/h)
    URBAN_MAX_SPEED = 16.7           # m/s (~60 km/h)

    def __init__(self, dt: float = 0.01):
        self._dt = dt
        self._curvature_avg = MovingAverage(window_size=50)  # 0.5s at 100Hz
        self._width_avg = MovingAverage(window_size=100)      # 1s
        self._high_curvature_count: int = 0
        self._classification = RoadClassification()

    @property
    def classification(self) -> RoadClassification:
        return self._classification

    def update(
        self,
        vehicle_state: VehicleState,
        lane_state: LaneState,
        has_center_line: bool = True,
        has_edge_lines: bool = True,
    ) -> RoadClassification:
        """Update road classification."""
        avg_curvature = self._curvature_avg.update(abs(lane_state.road_curvature))
        avg_width = self._width_avg.update(lane_state.lane_width)
        speed = vehicle_state.speed

        result = RoadClassification()
        result.detected_lane_width = avg_width
        result.detected_curvature = avg_curvature

        # Check for roundabout (sustained high curvature)
        if avg_curvature > self.ROUNDABOUT_CURVATURE:
            self._high_curvature_count += 1
        else:
            self._high_curvature_count = max(0, self._high_curvature_count - 1)

        # Roundabout if high curvature sustained for > 1 second
        if self._high_curvature_count > int(1.0 / self._dt):
            result.road_type = RoadType.ROUNDABOUT
            result.confidence = min(1.0, self._high_curvature_count * self._dt / 2.0)
            result.is_roundabout_likely = True
        elif avg_width >= self.MOTORWAY_MIN_WIDTH and speed > self.MOTORWAY_MIN_SPEED:
            result.road_type = RoadType.MOTORWAY
            result.confidence = 0.8
        elif avg_width >= self.MOTORWAY_MIN_WIDTH and has_center_line and has_edge_lines:
            result.road_type = RoadType.DUAL_CARRIAGEWAY
            result.confidence = 0.7
        elif avg_width < self.NARROW_ROAD_MAX_WIDTH and not has_center_line:
            result.road_type = RoadType.RURAL_NARROW
            result.confidence = 0.7
            result.is_narrow = True
        elif avg_width < self.NARROW_ROAD_MAX_WIDTH:
            result.road_type = RoadType.SINGLE_CARRIAGEWAY
            result.confidence = 0.6
            result.is_narrow = True
        elif speed < self.URBAN_MAX_SPEED and not has_edge_lines:
            result.road_type = RoadType.URBAN
            result.confidence = 0.5
        else:
            result.road_type = RoadType.SINGLE_CARRIAGEWAY
            result.confidence = 0.4

        self._classification = result
        return result
