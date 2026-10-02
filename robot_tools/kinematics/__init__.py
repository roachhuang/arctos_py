"""
Kinematics Module for Small Robot Arm

This module provides forward and inverse kinematics for the robot arm.
"""

from .robotarm_class import ArctosArm
from .mdh_table import (
    THETA_OFFSETS_RAD,
    OFFICIAL_DH_ALPHA_RAD,
    OFFICIAL_DH_A_MM,
    OFFICIAL_DH_D_MM,
    OFFICIAL_DH_THETA_OFFSETS_RAD,
    ROS_TO_OFFICIAL_SIGN,
    ROS_TO_OFFICIAL_OFFSET_RAD,
    OFFICIAL_BASE_TO_ROS,
    OFFICIAL_TOOL_TO_ROS,
    mdh_tbl,
    mdh_params,
    std_dh_tbl,
    std_dh_params,
    DH_TO_URDF_TOOL,
    apply_urdf_tool_correction,
)

__all__ = [
    'ArctosArm',
    'mdh_tbl',
    'mdh_params',
    'std_dh_tbl',
    'std_dh_params',
    'THETA_OFFSETS_RAD',
    'OFFICIAL_DH_ALPHA_RAD',
    'OFFICIAL_DH_A_MM',
    'OFFICIAL_DH_D_MM',
    'OFFICIAL_DH_THETA_OFFSETS_RAD',
    'ROS_TO_OFFICIAL_SIGN',
    'ROS_TO_OFFICIAL_OFFSET_RAD',
    'OFFICIAL_BASE_TO_ROS',
    'OFFICIAL_TOOL_TO_ROS',
    'DH_TO_URDF_TOOL',
    'apply_urdf_tool_correction',
]
