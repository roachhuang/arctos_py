"""Arctos Arm Kinematics Module

This module implements the forward and inverse kinematics for the Arctos arm
based on the URDF joint chain (see poe.py).

Classes:
    ArctosArm: Kinematics implementation for the Arctos arm
"""

import numpy as np
from numpy import ndarray
from spatialmath import SE3

from robot_tools.models.arctos.profile import ARCTOS_6DOF_SPEC
from .numerical_ik import solve_bounded_ik
from .poe import (
    TCP_TOOL_LENGTH_MM,
    URDF_JOINT_AXES,
    URDF_JOINT_ORIGINS_MM,
    body_screws,
    fk_body,
    home_pose_from_urdf,
    jacobian_geometric,
    space_screws_from_urdf,
)
from .robotarm_independent_class import RobotArm
from .tooling import default_flange_to_tcp

class ArctosArm(RobotArm):
    """Arctos 6-DOF arm kinematics implementation.

    This class implements the specific kinematics for the Arctos arm,
    including forward and inverse kinematics, joint limits, and coordinate
    transformations between different reference frames.

    Attributes:
        dhTbl (ndarray): DH parameters table
        max_qlimits (tuple): Maximum joint angle limits in radians
        min_qlimits (tuple): Minimum joint angle limits in radians
        th_offset (tuple): Joint angle offsets in radians
        controller: Reference to the robot controller
        T_wd (ndarray): Transformation from world to desk frame
        T_w0_inv (ndarray): Inverse transformation from world to robot base frame
        T_6c_inv (ndarray): Inverse transformation from joint 6 to cup/tool frame
    """
    def __init__(self, mdh_tbl: ndarray):
        """Initialize the Arctos arm with DH parameters.

        Args:
            mdh_tbl (ndarray): modified-DH table, rows [alpha_{i-1}, a_{i-1}, d_i, theta_offset_i]; kept for
                get_t_0n, runtime FK/IK uses the URDF chain
         //设置电机1/电机4/电机6初始状态为非0状态 免于使用负数参数
        //例如:底盘一轴电机初始步进值为10000 moveTO(0)顺转90度 moveTO(10000)归位  moveTO(20000) 逆转90度

        //轴    脉冲范围(极小l~零位o~极大m)    ROS范围(Rl~Rm)      Studio<-->real      脉冲与转角对应公式             细分a   步距角b  传动比c   极大
        //J1    0~10240~20480              -120~120               0      0        y = x/240*20480+10240          32     1.8    4.8       m = 360/b*a*c/360*(abs(Rm-Rl))
        //J2    0~5582~14115               -78.5~120              0      -90      y = (x+78.5)/198.5*14115       32     1.8    4.0       m = 360/b*a*c/360*(abs(Rm-Rl))
        //J3    0~6569~22569               73.9~-180              0      90       y = (-x+73.9)/253.9*22569      32     1.8    5.0       m = 360/b*a*c/360*(abs(Rm-Rl))
        //J4    0~8960~17920               -180~180               0      0        y = x/360*17920+8960           32     1.8    2.8       m = 360/b*a*c/360*(abs(Rm-Rl))
        //J5    0~8400~10080               -45~225                0      -90      y = (x+45)/270*10080           32     1.8    2.1       m = 360/b*a*c/360*(abs(Rm-Rl))
        //J6    0~3200~6400                -180~180               0      0        y = x/360*6400+3200            32     1.8    1.0       m = 360/b*a*c/360*(abs(Rm-Rl))

        """
        super().__init__()
        self.dhTbl = mdh_tbl
        self.dof=6
        # Arctos limits and offsets from profile + official DH table.
        self.min_qlimits_deg = tuple(float(lim[0]) for lim in ARCTOS_6DOF_SPEC.joint_limits_deg)
        self.max_qlimits_deg = tuple(float(lim[1]) for lim in ARCTOS_6DOF_SPEC.joint_limits_deg)
        self.min_qlimits = tuple(np.radians(self.min_qlimits_deg))
        self.max_qlimits = tuple(np.radians(self.max_qlimits_deg))
        self.th_offsets = np.zeros(self.dof, dtype=float)
        # self.controller = None

        # Exact 6R chain from ros2_ws arctos_description/urdf/arctos.urdf.xacro; single
        # source of truth lives in poe.py. Copied so per-instance edits stay local.
        # Units: mm for origins, unit vectors for axes in each joint frame.
        self.urdf_joint_origins_mm = URDF_JOINT_ORIGINS_MM.copy()
        self.urdf_joint_axes = URDF_JOINT_AXES.copy()

        self.T_wd = np.eye(4)
        # robot_base_height = 287.87
        robot_base_height = 0
        T_w0 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, robot_base_height], [0, 0, 0, 1]])
        self.T_w0_inv = np.linalg.inv(T_w0)

        # Default TCP is the physical gripper-center point, 65 mm ahead of the flange.
        self.T_flange_to_tcp = default_flange_to_tcp(tool_length=TCP_TOOL_LENGTH_MM)
        self.T_6c_inv = np.linalg.inv(self.T_flange_to_tcp)
        self._last_ik_solution = np.zeros(self.dof)
        self._poe_cache: dict[str, tuple[bytes, ndarray, ndarray]] = {}
        self.T_dh_to_urdf = np.eye(4)
        self.T_urdf_to_dh = np.eye(4)

        # FK/IK model is now driven directly by the h/w-spec DH table.
        # URDF-derived masses (kg) from arctos_description/urdf/arctos.urdf:
        # Link_1_1..Link_5_1, and Link_6_1 + Gripper_1 + jaws lumped at joint 6.
        self.joint_masses_kg = np.array([3.0396, 2.527, 0.87, 1.006, 0.3344, 0.202], dtype=float)

        # 4x4 transformation matrix from end-effector frame to cup frame
        # tool frame. this is for generating T_6E (end-effector/gripper to {6})
        # t_6E = arctos_arm.pose2T([0.0, 0.0, 50.0, 180.0, -90.0, 0.0])
        # hand made T_6E: gripper's len + x:180,y:-90, z:0. see their coordiation system.

    def inertia(self, q):
        """Configuration-dependent toy inertia matrix (mass-scaled)."""
        # Simple example: inertia increases when arm is extended
        extension_factor = 1 + 0.5 * np.abs(q[1])  # Based on joint 2 angle
        base_inertia = np.diag(self.joint_masses_kg)
        return base_inertia * extension_factor

    def set_tool_transform(self, T_flange_to_tcp: ndarray) -> None:
        """Set the active tool/TCP transform from flange frame to TCP frame."""
        T_flange_to_tcp = np.asarray(T_flange_to_tcp, dtype=float)
        if T_flange_to_tcp.shape != (4, 4):
            raise ValueError("Tool transform must be a 4x4 homogeneous matrix.")
        self.T_flange_to_tcp = T_flange_to_tcp
        self.T_6c_inv = np.linalg.inv(self.T_flange_to_tcp)

    def flange_to_tcp(self, T_base_flange: ndarray) -> ndarray:
        """Map a base-frame flange pose to the active TCP pose."""
        return np.asarray(T_base_flange, dtype=float) @ self.T_flange_to_tcp

    def tcp_to_flange(self, T_base_tcp: ndarray) -> ndarray:
        """Map a base-frame TCP pose to the corresponding flange pose."""
        return np.asarray(T_base_tcp, dtype=float) @ self.T_6c_inv

    def _poe_model(self, point: str) -> tuple[ndarray, ndarray]:
        """Body-frame PoE (M, B_list) for the flange or the active TCP, rebuilt if the chain or tool changes."""
        if point not in {"tcp", "flange"}:
            raise ValueError("point must be 'tcp' or 'flange'")
        key = (
            self.urdf_joint_origins_mm.tobytes()
            + self.urdf_joint_axes.tobytes()
            + (self.T_flange_to_tcp.tobytes() if point == "tcp" else b"")
        )
        cached = self._poe_cache.get(point)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        S = space_screws_from_urdf(self.urdf_joint_origins_mm, self.urdf_joint_axes)
        M = home_pose_from_urdf(
            self.urdf_joint_origins_mm, self.T_flange_to_tcp if point == "tcp" else np.eye(4)
        )
        B = body_screws(S, M)
        self._poe_cache[point] = (key, M, B)
        return M, B

    def get_flange_pose(self, q)->ndarray:
        """Return the base-frame flange pose (product of exponentials, see poe.py)."""
        return self._fk_flange_model(q)

    def get_tcp_pose(self, q)->ndarray:
        """Return the base-frame TCP pose for the active tool transform."""
        return self.flange_to_tcp(self.get_flange_pose(q))

    def compute_jacobian(self, q, *, frame: str = "base", point: str = "tcp")->ndarray:
        """Compute the geometric Jacobian for the active tool point.

        Args:
            q: Joint angles in radians (6x1)
            frame: Output frame, either ``"base"`` or ``"body"``
            point: Point of interest, either ``"tcp"`` or ``"flange"``

        Returns:
            6xN Jacobian matrix
        """
        M, B = self._poe_model(point)
        return jacobian_geometric(np.asarray(q, dtype=float) + self.th_offsets, M, B, frame=frame)

    def jacob0(self, q)->ndarray:
        """Compatibility wrapper for the base-frame Jacobian at the active TCP."""
        return self.compute_jacobian(q, frame="base", point="tcp")

    def convert_p_dc_to_tcp(self, p:tuple)->ndarray:
        """
        Convert a desk/cup pose to the robot base-frame TCP transform.

        Args:
            p (tuple): A 6-element tuple containing (x, y, z, roll, pitch, yaw) in mm and radians.

        Returns:
            ndarray: 4x4 transformation matrix representing the TCP pose in the robot base frame.
        """

        T_dc = SE3.Trans(p[0:3]) * SE3.RPY(p[3:6], order="zyx", unit="rad")
        T_wc = self.T_wd @ T_dc.A
        return self.T_w0_inv @ T_wc

    def convert_p_dc_to_T06(self, p:tuple)->ndarray:
        """
        Convert a desk/cup pose to the robot's joint-space transformation matrix T0_6.

        Args:
            p (tuple): A 6-element tuple containing (x, y, z, roll, pitch, yaw) in mm and radians.

        Returns:
            ndarray: 4x4 transformation matrix representing the pose in the robot's joint frame.
        """

        return self.tcp_to_flange(self.convert_p_dc_to_tcp(p))

    def limit_joint_angles(self, angles):
        """Limit joint angles to specified max/min values.

        Args:
            angles (list or tuple): Joint angles to be limited

        Returns:
            list: Joint angles clipped to the allowed range

        Raises:
            ValueError: If the input angles list length doesn't match limits length
        """
        if len(angles) != len(self.max_qlimits) or len(angles) != len(self.min_qlimits):
            raise ValueError("Angle and qlimit lists must have the same length.")
        # note that j4 can move only when j3 < 63.9
        return [
            max(min(a, max_val), min_val)
            for a, max_val, min_val in zip(angles, self.max_qlimits, self.min_qlimits)
        ]

    # @hlp.timer
    def ik_flange(self, T_06: ndarray) -> tuple | None:
        """Solve IK for a base-frame flange target."""
        q_ros_sol = solve_bounded_ik(
            self._fk_flange_model,
            T_06,
            self.min_qlimits,
            self.max_qlimits,
            q_hint=self._last_ik_solution.copy(),
        )
        if q_ros_sol is None:
            return None
        self._last_ik_solution = q_ros_sol
        return tuple(q_ros_sol)

    def ik_tcp(self, T_base_tcp: ndarray) -> tuple | None:
        """Solve IK for a base-frame TCP target using the active tool transform."""
        return self.ik_flange(self.tcp_to_flange(T_base_tcp))

    def ik(self, T_06: ndarray) -> tuple | None:
        """Compatibility wrapper: solve IK for a base-frame TCP target."""
        return self.ik_tcp(T_06)

    # todo: fk taks care of qs wrt t06 instead of t0-cup. don't do the transformation in fk.
    # @hlp.timer
    def fk_flange(self, q_rad:tuple) -> ndarray:
        """
        Return the base-frame flange pose for the joint configuration.
        """
        return self._fk_flange_model(q_rad)

    def fk_tcp(self, q_rad:tuple) -> ndarray:
        """Return the base-frame TCP pose for the joint configuration."""
        return self.get_tcp_pose(q_rad)

    def fk(self, q_rad:tuple) -> ndarray:
        """Compatibility wrapper: return the active TCP pose."""
        return self.fk_tcp(q_rad)

    def _fk_flange_model(self, q_rad: ndarray) -> ndarray:
        """Product-of-exponentials FK from the exact URDF joint origins/axes to the flange."""
        M, B = self._poe_model("flange")
        return fk_body(np.asarray(q_rad, dtype=float) + self.th_offsets, M, B)

        # # print('t: ', np.around(T, 2))
        # Xfk = np.zeros((6,), dtype=np.float64)
        # # get position from transformation matrix
        # position = T[0:3, 3]

        # Xfk[4] = np.arctan2(np.sqrt(T[2, 0] ** 2 + T[2, 1] ** 2), T[2, 2])
        # Xfk[3] = np.arctan2(T[1, 2] / np.sin(Xfk[4]), T[0, 2] / np.sin(Xfk[4]))
        # Xfk[5] = np.arctan2(T[2, 1] / np.sin(Xfk[4]), -T[2, 0] / np.sin(Xfk[4]))

        # # convert to degree
        # orientation = np.degrees(Xfk[3:6])
        # return (position, orientation)
