
from roboticstoolbox import RevoluteDH
import numpy as np
from .tooling import default_flange_to_tcp

"""Standard DH table for Arctos kinematics.

Active/default parameters below follow the official Arctos DH table shown in
the vendor frame diagram (the image you shared).
Units:
- lengths: millimeters (mm)
- angles: radians (rad)
"""

# Official Arctos DH from vendor image/table.
OFFICIAL_DH_ALPHA_RAD = np.radians([0.0, -90.0, 0.0, 0.0, 90.0, -90.0])
OFFICIAL_DH_A_MM = np.array([0.0, 20.174, 260.986, 19.219, 0.0, 0.0], dtype=float)
OFFICIAL_DH_D_MM = np.array([287.87, 0.0, 0.0, 260.753, 0.0, 74.745], dtype=float)
OFFICIAL_DH_THETA_OFFSETS_RAD = np.radians([0.0, -90.0, 0.0, 0.0, 0.0, 180.0])

a0, a1, a2, a3, a4, a5 = OFFICIAL_DH_A_MM
d1, d2, d3, d4, d5, d6 = OFFICIAL_DH_D_MM
al0, al1, al2, al3, al4, al5 = OFFICIAL_DH_ALPHA_RAD
th1, th2, th3, th4, th5, th6 = OFFICIAL_DH_THETA_OFFSETS_RAD

THETA_OFFSETS_RAD = (th1, th2, th3, th4, th5, th6)

# The controller-level API now targets the physical gripper-center TCP, 65 mm
# ahead of the flange, so keep the RTB helper aligned with that convention.
DH_TO_URDF_TOOL = default_flange_to_tcp(tool_length=65.0)

# Explicit ROS<->official mapping layer.
# q_official = ROS_TO_OFFICIAL_SIGN * q_ros + ROS_TO_OFFICIAL_OFFSET_RAD
ROS_TO_OFFICIAL_SIGN = np.array([1.0, -1.0, 1.0, 1.0, -1.0, 1.0], dtype=float)
ROS_TO_OFFICIAL_OFFSET_RAD = np.zeros(6, dtype=float)

# Pose mapping:
# T_ros_tool = OFFICIAL_BASE_TO_ROS @ T_official_tool @ OFFICIAL_TOOL_TO_ROS
# Calibrated to match sample:
# q(deg)=(74,2,43,17,67,-80) -> pose(mm,rad)=(258,-67,367, 0.35,1.042,1.78)
OFFICIAL_BASE_TO_ROS = np.array(
    [
        [-0.29252824, -0.04393154, 0.95524722, 188.51951477],
        [-0.76990374, 0.60330270, -0.20802423, 74.58949340],
        [-0.56716440, -0.79630137, -0.21030614, 707.43994140],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)
OFFICIAL_TOOL_TO_ROS = np.eye(4, dtype=float)

# Standard DH table for robotics toolbox
std_dh_tbl = [
    RevoluteDH(d=d1, a=a0, alpha=al0, offset=th1),      # Joint 1
    RevoluteDH(d=d2, a=a1, alpha=al1, offset=th2),      # Joint 2
    RevoluteDH(d=d3, a=a2, alpha=al2, offset=th3),      # Joint 3
    RevoluteDH(d=d4, a=a3, alpha=al3, offset=th4),      # Joint 4
    RevoluteDH(d=d5, a=a4, alpha=al4, offset=th5),      # Joint 5
    RevoluteDH(d=d6, a=a5, alpha=al5, offset=th6),      # Joint 6
]

# DH parameters array [alpha, a, d] for custom kinematics
std_dh_params = np.array([
    [al0, a0, d1],
    [al1, a1, d2],
    [al2, a2, d3],
    [al3, a3, d4],
    [al4, a4, d5],
    [al5, a5, d6],
])


def apply_urdf_tool_correction(dh_robot) -> None:
    """Mutates a DHRobot so fkine()/ikine_* use URDF-consistent tool orientation."""
    dh_robot.tool = DH_TO_URDF_TOOL
