"""
Road parameters for European and UK driving conditions.
Covers EU regulations (Vienna Convention) and UK-specific requirements.
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


class DrivingSide(Enum):
    RIGHT = auto()  # Continental Europe
    LEFT = auto()   # UK, Ireland, Cyprus, Malta


class RoadType(Enum):
    MOTORWAY = auto()           # Autoroute, Autobahn, Motorway
    DUAL_CARRIAGEWAY = auto()   # A-road with central reservation
    SINGLE_CARRIAGEWAY = auto() # A/B-road, single lane each direction
    URBAN = auto()              # City streets
    RURAL_NARROW = auto()       # Country lanes (UK B-roads, French D-roads)
    ROUNDABOUT = auto()         # Circular junction


class CountryProfile(Enum):
    UK = auto()
    FRANCE = auto()
    GERMANY = auto()
    ITALY = auto()
    SPAIN = auto()
    NETHERLANDS = auto()
    BELGIUM = auto()
    GENERIC_EU = auto()


@dataclass
class LaneGeometry:
    """Lane width and marking specifications."""
    lane_width: float           # m, standard lane width
    lane_width_min: float       # m, minimum lane width (narrow sections)
    shoulder_width: float       # m, hard shoulder width
    marking_width: float = 0.15 # m, lane marking width
    edge_line_offset: float = 0.0  # m, offset of edge line from road edge


@dataclass
class RoadProfile:
    """Complete road profile for a specific country/road combination."""
    country: CountryProfile
    driving_side: DrivingSide
    road_type: RoadType
    lane_geometry: LaneGeometry
    speed_limit: float          # m/s
    has_center_line: bool = True
    has_edge_lines: bool = True
    has_cat_eyes: bool = False  # Raised pavement markers (common in UK)
    has_rumble_strips: bool = False
    typical_curvature_range: tuple = (0.0, 0.01)  # 1/m, min/max typical curvature


# ============================================================
# UK Road Profiles
# ============================================================

UK_MOTORWAY = RoadProfile(
    country=CountryProfile.UK,
    driving_side=DrivingSide.LEFT,
    road_type=RoadType.MOTORWAY,
    lane_geometry=LaneGeometry(
        lane_width=3.65,
        lane_width_min=3.25,
        shoulder_width=3.3,
        marking_width=0.10,
    ),
    speed_limit=31.3,  # 70 mph
    has_center_line=True,
    has_edge_lines=True,
    has_cat_eyes=True,
    has_rumble_strips=True,
    typical_curvature_range=(0.0, 0.005),
)

UK_DUAL_CARRIAGEWAY = RoadProfile(
    country=CountryProfile.UK,
    driving_side=DrivingSide.LEFT,
    road_type=RoadType.DUAL_CARRIAGEWAY,
    lane_geometry=LaneGeometry(
        lane_width=3.50,
        lane_width_min=2.75,  # narrow sections exist
        shoulder_width=1.0,
        marking_width=0.10,
    ),
    speed_limit=31.3,  # 70 mph
    has_center_line=True,
    has_edge_lines=True,
    has_cat_eyes=True,
    typical_curvature_range=(0.0, 0.01),
)

UK_SINGLE_CARRIAGEWAY = RoadProfile(
    country=CountryProfile.UK,
    driving_side=DrivingSide.LEFT,
    road_type=RoadType.SINGLE_CARRIAGEWAY,
    lane_geometry=LaneGeometry(
        lane_width=3.25,
        lane_width_min=2.50,  # B-roads can be very narrow
        shoulder_width=0.5,
        marking_width=0.10,
    ),
    speed_limit=26.8,  # 60 mph
    has_center_line=True,
    has_edge_lines=False,  # often missing on narrow roads
    has_cat_eyes=True,
    typical_curvature_range=(0.0, 0.02),
)

UK_RURAL_NARROW = RoadProfile(
    country=CountryProfile.UK,
    driving_side=DrivingSide.LEFT,
    road_type=RoadType.RURAL_NARROW,
    lane_geometry=LaneGeometry(
        lane_width=2.75,
        lane_width_min=2.0,   # single-track roads with passing places
        shoulder_width=0.3,
        marking_width=0.10,
    ),
    speed_limit=26.8,  # 60 mph (national speed limit)
    has_center_line=False,  # often no center line
    has_edge_lines=False,
    has_cat_eyes=False,
    typical_curvature_range=(0.0, 0.05),
)

UK_URBAN = RoadProfile(
    country=CountryProfile.UK,
    driving_side=DrivingSide.LEFT,
    road_type=RoadType.URBAN,
    lane_geometry=LaneGeometry(
        lane_width=3.00,
        lane_width_min=2.50,  # parked cars reduce effective width
        shoulder_width=0.0,
        marking_width=0.10,
    ),
    speed_limit=13.4,  # 30 mph
    has_center_line=True,
    has_edge_lines=False,
    typical_curvature_range=(0.0, 0.03),
)

UK_ROUNDABOUT = RoadProfile(
    country=CountryProfile.UK,
    driving_side=DrivingSide.LEFT,
    road_type=RoadType.ROUNDABOUT,
    lane_geometry=LaneGeometry(
        lane_width=3.50,
        lane_width_min=2.75,
        shoulder_width=0.0,
        marking_width=0.15,
    ),
    speed_limit=13.4,  # typically 30 mph or less
    has_center_line=False,
    has_edge_lines=True,
    typical_curvature_range=(0.02, 0.10),  # tight curvature
)


# ============================================================
# Continental Europe Road Profiles
# ============================================================

EU_MOTORWAY = RoadProfile(
    country=CountryProfile.GENERIC_EU,
    driving_side=DrivingSide.RIGHT,
    road_type=RoadType.MOTORWAY,
    lane_geometry=LaneGeometry(
        lane_width=3.75,
        lane_width_min=3.50,
        shoulder_width=3.0,
        marking_width=0.15,
    ),
    speed_limit=36.1,  # 130 km/h (France, common EU)
    has_center_line=True,
    has_edge_lines=True,
    has_rumble_strips=True,
    typical_curvature_range=(0.0, 0.003),
)

EU_DUAL_CARRIAGEWAY = RoadProfile(
    country=CountryProfile.GENERIC_EU,
    driving_side=DrivingSide.RIGHT,
    road_type=RoadType.DUAL_CARRIAGEWAY,
    lane_geometry=LaneGeometry(
        lane_width=3.50,
        lane_width_min=3.00,
        shoulder_width=1.5,
        marking_width=0.15,
    ),
    speed_limit=30.6,  # 110 km/h
    has_center_line=True,
    has_edge_lines=True,
    typical_curvature_range=(0.0, 0.008),
)

EU_SINGLE_CARRIAGEWAY = RoadProfile(
    country=CountryProfile.GENERIC_EU,
    driving_side=DrivingSide.RIGHT,
    road_type=RoadType.SINGLE_CARRIAGEWAY,
    lane_geometry=LaneGeometry(
        lane_width=3.25,
        lane_width_min=2.75,
        shoulder_width=0.75,
        marking_width=0.12,
    ),
    speed_limit=25.0,  # 90 km/h
    has_center_line=True,
    has_edge_lines=False,  # often missing on rural routes
    typical_curvature_range=(0.0, 0.015),
)

EU_RURAL_NARROW = RoadProfile(
    country=CountryProfile.GENERIC_EU,
    driving_side=DrivingSide.RIGHT,
    road_type=RoadType.RURAL_NARROW,
    lane_geometry=LaneGeometry(
        lane_width=2.75,
        lane_width_min=2.25,
        shoulder_width=0.3,
        marking_width=0.10,
    ),
    speed_limit=19.4,  # 70 km/h
    has_center_line=False,
    has_edge_lines=False,
    typical_curvature_range=(0.0, 0.04),
)

EU_URBAN = RoadProfile(
    country=CountryProfile.GENERIC_EU,
    driving_side=DrivingSide.RIGHT,
    road_type=RoadType.URBAN,
    lane_geometry=LaneGeometry(
        lane_width=3.00,
        lane_width_min=2.50,
        shoulder_width=0.0,
        marking_width=0.12,
    ),
    speed_limit=13.9,  # 50 km/h
    has_center_line=True,
    has_edge_lines=False,
    typical_curvature_range=(0.0, 0.025),
)

EU_ROUNDABOUT = RoadProfile(
    country=CountryProfile.GENERIC_EU,
    driving_side=DrivingSide.RIGHT,
    road_type=RoadType.ROUNDABOUT,
    lane_geometry=LaneGeometry(
        lane_width=3.50,
        lane_width_min=3.00,
        shoulder_width=0.0,
        marking_width=0.15,
    ),
    speed_limit=13.9,  # 50 km/h or less
    has_center_line=False,
    has_edge_lines=True,
    typical_curvature_range=(0.015, 0.08),
)


# France-specific profiles
FRANCE_DEPARTEMENTALE = RoadProfile(
    country=CountryProfile.FRANCE,
    driving_side=DrivingSide.RIGHT,
    road_type=RoadType.RURAL_NARROW,
    lane_geometry=LaneGeometry(
        lane_width=2.75,
        lane_width_min=2.25,
        shoulder_width=0.5,
        marking_width=0.10,
    ),
    speed_limit=22.2,  # 80 km/h
    has_center_line=True,  # usually present on D-roads
    has_edge_lines=False,
    typical_curvature_range=(0.0, 0.03),
)


# Lookup table
ROAD_PROFILES = {
    # UK
    (CountryProfile.UK, RoadType.MOTORWAY): UK_MOTORWAY,
    (CountryProfile.UK, RoadType.DUAL_CARRIAGEWAY): UK_DUAL_CARRIAGEWAY,
    (CountryProfile.UK, RoadType.SINGLE_CARRIAGEWAY): UK_SINGLE_CARRIAGEWAY,
    (CountryProfile.UK, RoadType.RURAL_NARROW): UK_RURAL_NARROW,
    (CountryProfile.UK, RoadType.URBAN): UK_URBAN,
    (CountryProfile.UK, RoadType.ROUNDABOUT): UK_ROUNDABOUT,
    # EU
    (CountryProfile.GENERIC_EU, RoadType.MOTORWAY): EU_MOTORWAY,
    (CountryProfile.GENERIC_EU, RoadType.DUAL_CARRIAGEWAY): EU_DUAL_CARRIAGEWAY,
    (CountryProfile.GENERIC_EU, RoadType.SINGLE_CARRIAGEWAY): EU_SINGLE_CARRIAGEWAY,
    (CountryProfile.GENERIC_EU, RoadType.RURAL_NARROW): EU_RURAL_NARROW,
    (CountryProfile.GENERIC_EU, RoadType.URBAN): EU_URBAN,
    (CountryProfile.GENERIC_EU, RoadType.ROUNDABOUT): EU_ROUNDABOUT,
    (CountryProfile.FRANCE, RoadType.RURAL_NARROW): FRANCE_DEPARTEMENTALE,
}


def get_road_profile(country: CountryProfile, road_type: RoadType) -> RoadProfile:
    """Get road profile, falling back to generic EU if country-specific not found."""
    key = (country, road_type)
    if key in ROAD_PROFILES:
        return ROAD_PROFILES[key]
    # Fallback to generic EU for right-hand-drive EU countries
    fallback_key = (CountryProfile.GENERIC_EU, road_type)
    if fallback_key in ROAD_PROFILES:
        return ROAD_PROFILES[fallback_key]
    raise ValueError(f"No road profile for {country}, {road_type}")
