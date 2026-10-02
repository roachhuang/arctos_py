"""Modified (Craig) DH table for Arctos kinematics.

Convention: each table row i is  alpha_{i-1}, a_{i-1}, d_i, theta_i(offset) and the link
transform is  T = Rx(alpha_{i-1}) Tx(a_{i-1}) Rz(theta_i) Tz(d_i).
Use roboticstoolbox RevoluteMDH (NOT RevoluteDH, which is standard DH).

Fix vs the previous version:
  * the table is modified DH, so it is built with RevoluteMDH;
  * alpha_3 (row 4) corrected from 0 to -90 deg (J3 and J4 axes are perpendicular);
  * ROS<->official signs, offsets and base/tool transforms recalibrated against the
    ROS2 arctos_description URDF (joints X,Y,Z,A,B,C) with the corrected model.

The URDF chain (poe.URDF_*, ArctosArm) is the source of truth for kinematics; this table
is kept as an independent sanity check (same joint axes / orientation, link lengths within
a few mm, see test_poe.TestPoECrossCheck).

Units: lengths in millimetres, angles in radians.
"""

from roboticstoolbox import DHRobot, RevoluteMDH
import numpy as np
from .tooling import default_flange_to_tcp

# ---------------------------------------------------------------------------
# Official Arctos DH (modified/Craig layout). Row i -> alpha_{i-1}, a_{i-1}, d_i, offset_i
# ---------------------------------------------------------------------------
OFFICIAL_DH_ALPHA_RAD = np.radians([0.0, -90.0, 0.0, -90.0, 90.0, -90.0])  # alpha_3: 0 -> -90
OFFICIAL_DH_A_MM = np.array([0.0, 20.174, 260.986, 19.219, 0.0, 0.0], dtype=float)
OFFICIAL_DH_D_MM = np.array([287.87, 0.0, 0.0, 260.753, 0.0, 74.745], dtype=float)
OFFICIAL_DH_THETA_OFFSETS_RAD = np.radians([0.0, -90.0, 0.0, 0.0, 0.0, 180.0])

a0, a1, a2, a3, a4, a5 = OFFICIAL_DH_A_MM            # a_{i-1}
d1, d2, d3, d4, d5, d6 = OFFICIAL_DH_D_MM
al0, al1, al2, al3, al4, al5 = OFFICIAL_DH_ALPHA_RAD  # alpha_{i-1}
th1, th2, th3, th4, th5, th6 = OFFICIAL_DH_THETA_OFFSETS_RAD

THETA_OFFSETS_RAD = (th1, th2, th3, th4, th5, th6)

# ---------------------------------------------------------------------------
# ROS <-> official mapping (calibrated against the ROS2 arctos_description URDF).
#   q_official = ROS_TO_OFFICIAL_SIGN * q_ros + ROS_TO_OFFICIAL_OFFSET_RAD
# NOTE: theta_1 offset and the theta_6 offset are only defined together with the
# base / tool transforms below; change one and you must re-fit the other.
# ---------------------------------------------------------------------------
ROS_TO_OFFICIAL_SIGN = np.array([1.0, 1.0, 1.0, -1.0, 1.0, 1.0], dtype=float)  # C axis 0 -1 0 in URDF
ROS_TO_OFFICIAL_OFFSET_RAD = np.radians([0.0, 0.0, 0.0, 180.0, 0.0, -90.0])

# Pose mapping (mm):
#   T_ros_link6 = OFFICIAL_BASE_TO_ROS @ T_official_flange @ OFFICIAL_FLANGE_TO_ROS_LINK6
# where T_official_flange is the FK of MDH frame 6 (no 65 mm TCP tool applied).
# If your T_official includes DH_TO_URDF_TOOL, right-multiply by inv(DH_TO_URDF_TOOL) first.
OFFICIAL_BASE_TO_ROS = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)  # Rz(-90 deg)
OFFICIAL_FLANGE_TO_ROS_LINK6 = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, -33.35],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)
OFFICIAL_TOOL_TO_ROS = OFFICIAL_FLANGE_TO_ROS_LINK6  # legacy name

# The controller-level API targets the physical gripper-center TCP, 65 mm ahead of the
# URDF flange along its approach axis. The DH flange sits ~32.5 mm further out, so the
# DH tool is chained through Link_6_1 to land on the same TCP as ArctosArm.
DH_TO_URDF_TOOL = OFFICIAL_FLANGE_TO_ROS_LINK6 @ default_flange_to_tcp(tool_length=65.0)

# ---------------------------------------------------------------------------
# Robotics Toolbox model (MODIFIED DH)
# ---------------------------------------------------------------------------
mdh_tbl = [
    RevoluteMDH(alpha=al0, a=a0, d=d1, offset=th1),  # Joint 1
    RevoluteMDH(alpha=al1, a=a1, d=d2, offset=th2),  # Joint 2
    RevoluteMDH(alpha=al2, a=a2, d=d3, offset=th3),  # Joint 3
    RevoluteMDH(alpha=al3, a=a3, d=d4, offset=th4),  # Joint 4
    RevoluteMDH(alpha=al4, a=a4, d=d5, offset=th5),  # Joint 5
    RevoluteMDH(alpha=al5, a=a5, d=d6, offset=th6),  # Joint 6
]

# Columns: [alpha_{i-1}, a_{i-1}, d_i, theta_offset_i]  (theta offset now included)
mdh_params = np.array([
    [al0, a0, d1, th1],
    [al1, a1, d2, th2],
    [al2, a2, d3, th3],
    [al3, a3, d4, th4],
    [al4, a4, d5, th5],
    [al5, a5, d6, th6],
])


def mdh_transform(alpha: float, a: float, d: float, theta: float) -> np.ndarray:
    """Craig link transform  Rx(alpha) Tx(a) Rz(theta) Tz(d)  (use for custom kinematics)."""
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st, 0.0, a],
        [st * ca, ct * ca, -sa, -sa * d],
        [st * sa, ct * sa, ca, ca * d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def mdh_fk(q_official) -> np.ndarray:
    """FK of MDH frame 6 (flange) from official joint angles, mm / rad."""
    T = np.eye(4)
    for (alpha, a, d, offset), q in zip(mdh_params, q_official):
        T = T @ mdh_transform(alpha, a, d, q + offset)
    return T


def ros_to_official_q(q_ros) -> np.ndarray:
    return ROS_TO_OFFICIAL_SIGN * np.asarray(q_ros, float) + ROS_TO_OFFICIAL_OFFSET_RAD


def official_to_ros_q(q_off) -> np.ndarray:
    return (np.asarray(q_off, float) - ROS_TO_OFFICIAL_OFFSET_RAD) * ROS_TO_OFFICIAL_SIGN


def flange_pose_in_ros_link6(q_ros) -> np.ndarray:
    """URDF Link_6_1 pose in base_link (mm) predicted from ROS joint values."""
    return OFFICIAL_BASE_TO_ROS @ mdh_fk(ros_to_official_q(q_ros)) @ OFFICIAL_FLANGE_TO_ROS_LINK6


def apply_urdf_tool_correction(dh_robot) -> None:
    """Mutates a DHRobot so fkine()/ikine_* use URDF-consistent tool orientation."""
    dh_robot.tool = DH_TO_URDF_TOOL


def mdh_fkine_ros(robot: DHRobot, q_ros) -> np.ndarray:
    """TCP pose in the ROS base frame (mm) of a DHRobot built from mdh_tbl, from ROS joint values."""
    return OFFICIAL_BASE_TO_ROS @ robot.fkine(ros_to_official_q(q_ros)).A


def mdh_ikine_ros(robot: DHRobot, T_ros: np.ndarray, q0_ros=None, **kwargs):
    """RTB ikine_LM for a ROS-frame TCP target. Returns (q_ros, solution); q_ros is None on failure."""
    from spatialmath import SE3

    q0 = ros_to_official_q(np.zeros(6) if q0_ros is None else q0_ros)
    T_off = np.linalg.inv(OFFICIAL_BASE_TO_ROS) @ np.asarray(T_ros, float)
    sol = robot.ikine_LM(SE3(T_off, check=False), q0=q0, **kwargs)
    return (official_to_ros_q(sol.q) if sol.success else None), sol


# Deprecated aliases (pre-rename names; the table is modified DH, not standard DH).
std_dh_tbl = mdh_tbl
std_dh_params = mdh_params
