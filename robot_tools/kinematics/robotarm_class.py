"""Small Robot Arm Kinematics Module

This module implements the forward and inverse kinematics for the small robot arm
based on the standard Denavit-Hartenberg parameters.

Classes:
    SmallRbtArm: Kinematics implementation for the specific robot arm
"""

import numpy as np
from numpy import ndarray
from spatialmath import SE3
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from robot_tools.arctos.profile import ARCTOS_6DOF_SPEC
from .robotarm_independent_class import RobotArm

class SmallRbtArm(RobotArm):
    """Small Robot Arm kinematics implementation.

    This class implements the specific kinematics for the small robot arm,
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
    def __init__(self, std_dh_tbl: ndarray):
        """Initialize the small robot arm with DH parameters.

        Args:
            std_dh_tbl (ndarray): Standard DH parameters table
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
        self.dhTbl = std_dh_tbl
        self.dof=6
        # Arctos limits and offsets from profile + official DH table.
        self.min_qlimits_deg = tuple(float(lim[0]) for lim in ARCTOS_6DOF_SPEC.joint_limits_deg)
        self.max_qlimits_deg = tuple(float(lim[1]) for lim in ARCTOS_6DOF_SPEC.joint_limits_deg)
        self.min_qlimits = tuple(np.radians(self.min_qlimits_deg))
        self.max_qlimits = tuple(np.radians(self.max_qlimits_deg))
        self.th_offsets = np.zeros(self.dof, dtype=float)
        # self.controller = None

        # Exact 6R chain from arctos_description/urdf/arctos.urdf.
        # Units: mm for origins, unit vectors for axes in each joint frame.
        self.urdf_joint_origins_mm = np.array(
            [
                [0.0, 0.0, 112.6],        # X_joint
                [0.0, -20.356, 175.0],    # Y_joint
                [0.0, 1.365, 261.035],    # Z_joint
                [0.0, -138.81, 21.7651],  # A_joint
                [0.0, -125.43, -1.84],    # B_joint
                [0.0, -39.8, 0.0],        # C_joint
            ],
            dtype=float,
        )
        self.urdf_joint_axes = np.array(
            [
                [0.0, 0.0, 1.0],   # X_joint
                [1.0, 0.0, 0.0],   # Y_joint
                [1.0, 0.0, 0.0],   # Z_joint
                [0.0, 1.0, 0.0],   # A_joint
                [-1.0, 0.0, 0.0],  # B_joint
                [0.0, 1.0, 0.0],   # C_joint
            ],
            dtype=float,
        )

        self.T_wd = np.eye(4)
        # robot_base_height = 287.87
        robot_base_height = 0
        T_w0 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, robot_base_height], [0, 0, 0, 1]])
        self.T_w0_inv = np.linalg.inv(T_w0)

        tool_length = 0.0
        T_6c = np.array([[0, 0, 1, 0], [0, -1, 0, 0], [1, 0, 0, tool_length], [0, 0, 0, 1]])
        self.T_6c_inv = np.linalg.inv(T_6c)
        self._last_ik_solution = np.zeros(self.dof)
        self.T_dh_to_urdf = np.eye(4)
        self.T_urdf_to_dh = np.eye(4)

        # FK/IK model is now driven directly by the h/w-spec DH table.
        # URDF-derived masses (kg) from arctos_description/urdf/arctos.urdf:
        # Link_1_1..Link_5_1, and Link_6_1 + Gripper_1 + jaws lumped at joint 6.
        self.joint_masses_kg = np.array([3.0396, 2.527, 0.87, 1.006, 0.3344, 0.202], dtype=float)

        # 4x4 transformation matrix from end-effector frame to cup frame
        # tool frame. this is for generating T_6E (end-effector/gripper to {6})
        # t_6E = smallRobotArm.pose2T([0.0, 0.0, 50.0, 180.0, -90.0, 0.0])
        # hand made T_6E: gripper's len + x:180,y:-90, z:0. see their coordiation system.

    def inertia(self, q):
        """Configuration-dependent toy inertia matrix (mass-scaled)."""
        # Simple example: inertia increases when arm is extended
        extension_factor = 1 + 0.5 * np.abs(q[1])  # Based on joint 2 angle
        base_inertia = np.diag(self.joint_masses_kg)
        return base_inertia * extension_factor

    def jacob0(self, q)->ndarray:
        """Compute geometric Jacobian in base frame from the URDF joint chain.

        Args:
            q: Joint angles in radians (6x1)

        Returns:
            6x6 Jacobian matrix in world frame coordinates
        """
        n = len(q)
        J = np.zeros((6, n))

        # Compute joint axes/origins in base frame while traversing chain.
        T = np.eye(4)
        p_list = []
        z_list = []
        for i in range(n):
            t_origin = np.eye(4)
            t_origin[:3, 3] = self.urdf_joint_origins_mm[i]
            T_joint = T @ t_origin
            axis_local = self.urdf_joint_axes[i]
            axis_base = T_joint[:3, :3] @ axis_local
            axis_base = axis_base / np.linalg.norm(axis_base)
            p_list.append(T_joint[:3, 3].copy())
            z_list.append(axis_base)

            theta = q[i] + self.th_offsets[i]
            t_rot = np.eye(4)
            t_rot[:3, :3] = R.from_rotvec(axis_local * theta).as_matrix()
            T = T_joint @ t_rot

        p_n = T[:3, 3]

        # Compute Jacobian columns
        for i in range(n):
            z_i = z_list[i]
            p_i = p_list[i]
            J[:3, i] = np.cross(z_i, p_n - p_i)
            J[3:, i] = z_i

        return J

    def convert_p_dc_to_T06(self, p:tuple)->ndarray:
        """
        Convert a desk/cup pose to the robot's joint-space transformation matrix T0_6.

        Args:
            p (tuple): A 6-element tuple containing (x, y, z, roll, pitch, yaw) in mm and radians.

        Returns:
            ndarray: 4x4 transformation matrix representing the pose in the robot's joint frame.
        """

        T_dc = SE3.Trans(p[0:3]) * SE3.RPY(p[3:6], order="zyx", unit="rad")
        T_wc = self.T_wd @ T_dc.A
        T_06 = self.T_w0_inv @ T_wc @ self.T_6c_inv
        return T_06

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
    def ik(self, T_06: ndarray) -> tuple | None:
        """Numerical IK in ROS/URDF frame space."""
        q_ros_min = np.array(self.min_qlimits, dtype=float)
        q_ros_max = np.array(self.max_qlimits, dtype=float)
        q_ros_mid = 0.5 * (q_ros_min + q_ros_max)
        q_ros0 = np.clip(self._last_ik_solution.copy(), q_ros_min, q_ros_max)
        q_ros_span = q_ros_max - q_ros_min

        rng = np.random.default_rng(13)
        q_seeds = [q_ros0, q_ros_mid, np.zeros(self.dof), q_ros_min, q_ros_max]
        q_seeds.extend(
            [
                np.clip(q_ros0 + 0.15 * q_ros_span, q_ros_min, q_ros_max),
                np.clip(q_ros0 - 0.15 * q_ros_span, q_ros_min, q_ros_max),
                np.clip(q_ros_mid + 0.25 * q_ros_span, q_ros_min, q_ros_max),
                np.clip(q_ros_mid - 0.25 * q_ros_span, q_ros_min, q_ros_max),
            ]
        )
        for _ in range(16):
            q_seeds.append(rng.uniform(q_ros_min, q_ros_max))

        r_des = T_06[:3, :3]
        p_des = T_06[:3, 3]
        pos_scale_mm = 50.0

        def objective(q_ros):
            t_cur = self.new_fk(q_ros)
            p_err = (t_cur[:3, 3] - p_des) / pos_scale_mm
            r_cur = t_cur[:3, :3]
            r_err_mat = r_cur.T @ r_des
            r_err = R.from_matrix(r_err_mat).as_rotvec()
            return np.hstack((p_err, r_err))

        best = None
        best_cost = np.inf
        for seed in q_seeds:
            res = least_squares(
                objective,
                x0=np.clip(seed, q_ros_min, q_ros_max),
                bounds=(q_ros_min, q_ros_max),
                method="trf",
                max_nfev=1200,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
            )
            if res.cost < best_cost:
                best_cost = res.cost
                best = res

        if best is None:
            return None

        # Final local refinement from best seed.
        refine = least_squares(
            objective,
            x0=np.clip(best.x, q_ros_min, q_ros_max),
            bounds=(q_ros_min, q_ros_max),
            method="trf",
            max_nfev=800,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        q_ros_sol = np.clip(refine.x if refine.cost <= best_cost else best.x, q_ros_min, q_ros_max)
        q_ros_sol = np.clip(q_ros_sol, q_ros_min, q_ros_max)
        t_sol = self.new_fk(q_ros_sol)
        pos_err_mm = np.linalg.norm(t_sol[:3, 3] - T_06[:3, 3])
        ori_err_deg = np.degrees(
            np.linalg.norm(R.from_matrix(t_sol[:3, :3].T @ T_06[:3, :3]).as_rotvec())
        )
        if pos_err_mm > 20.0 or ori_err_deg > 20.0:
            return None

        self._last_ik_solution = q_ros_sol
        q_ros_sol = np.round(q_ros_sol, decimals=6)
        return tuple(q_ros_sol)

    # todo: fk taks care of qs wrt t06 instead of t0-cup. don't do the transformation in fk.
    # @hlp.timer
    def fk(self, q_rad:tuple) -> ndarray:
        """
        arg:
            q_rad(in rad) - joints value for the calculation of the forward kinematics
        return:
            Xfk - pos value for the calculation of the forward kinematics
        """
        return self.new_fk(q_rad)

    def new_fk(self, q_rad: tuple) -> ndarray:
        """URDF-chain forward kinematics exposed as explicit API."""
        return self._fk_urdf_model(q_rad)

    def _fk_dh_model(self, q_rad: ndarray) -> ndarray:
        """Backward-compatible entrypoint: runtime model uses URDF chain."""
        return self._fk_urdf_model(q_rad)

    def _fk_urdf_model(self, q_rad: ndarray) -> ndarray:
        """Forward kinematics from the exact URDF joint origins/axes."""
        t = np.eye(4)
        for i in range(self.dof):
            theta = q_rad[i] + self.th_offsets[i]
            t_origin = np.eye(4)
            t_origin[:3, 3] = self.urdf_joint_origins_mm[i]
            t_rot = np.eye(4)
            axis_local = self.urdf_joint_axes[i]
            t_rot[:3, :3] = R.from_rotvec(axis_local * theta).as_matrix()
            t = t @ t_origin @ t_rot
        return t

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
