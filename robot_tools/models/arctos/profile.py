"""Arctos 6-DOF specification profile.

This module centralizes Arctos metadata so code can port from the current
small arm constants without spreading hardcoded values.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ArctosAxisSpec:
    axis_name: str
    joint_name: str
    can_id: int
    # Physical motor->joint transmission ratio (motor revs per joint rev).
    gear_ratio_motor_to_joint: float
    # Optional reduced software ratio used by some legacy integrations.
    software_joint_reduction: float
    # +1/-1 sign mapping from joint positive direction to motor positive counts.
    joint_to_motor_sign: float = 1.0


@dataclass(frozen=True)
class ArctosSpec:
    dof: int
    max_reach_mm: float
    max_payload_kg: float
    nominal_repeatability_mm: float
    default_joint_velocity_deg_s: float
    axes: Tuple[ArctosAxisSpec, ...]
    # Keep conservative defaults until your exact unit calibration is measured.
    joint_limits_deg: Tuple[Tuple[float, float], ...]
    # Differential wrist actuator mixing: m5 = k*(B+C), m6 = k*(B-C).
    wrist_mix_k: float
    # Additional sign applied to motor 6 in the mixing path.
    wrist_motor6_sign: float


ARCTOS_6DOF_SPEC = ArctosSpec(
    dof=6,
    max_reach_mm=600.0,
    max_payload_kg=1.0,
    nominal_repeatability_mm=1.0,
    default_joint_velocity_deg_s=30.0,
    axes=(
        ArctosAxisSpec("X", "joint_1", 1, 13.5, 6.75, 1.0),
        # ROS2 control config uses negative transmission sign for Y_joint.
        ArctosAxisSpec("Y", "joint_2", 2, 150.0, 75.0, -1.0),
        ArctosAxisSpec("Z", "joint_3", 3, 150.0, 75.0, 1.0),
        ArctosAxisSpec("A", "joint_4", 4, 48.0, 24.0, 1.0),
        # URDF axis is -X for B_joint, so default sign is inverted.
        ArctosAxisSpec("B", "joint_5", 5, 67.82, 33.91, -1.0),
        ArctosAxisSpec("C", "joint_6", 6, 67.82, 33.91, 1.0),
    ),
    joint_limits_deg=(
        (-180.0, 180.0),   # X_joint
        (-55.0, 124.9),    # Y_joint: [-0.96, 2.18] rad
        (-90.0, 70.0),     # Z_joint: [-pi/2, 70deg]
        (-180.0, 180.0),   # A_joint
        (-88.8, 88.8),     # B_joint: [-1.55, 1.55] rad
        (-180.0, 180.0),   # C_joint
    ),
    wrist_mix_k=0.5,
    wrist_motor6_sign=-1.0,
)
