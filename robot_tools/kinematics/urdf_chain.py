"""URDF-chain forward-kinematics and Jacobian helpers."""

import numpy as np
from scipy.spatial.transform import Rotation as R


def forward_kinematics(origins_mm, axes, q_rad, theta_offsets):
    """Evaluate chain FK from per-joint origins and axes."""
    q_rad = np.asarray(q_rad, dtype=float)
    T = np.eye(4)
    for i in range(len(q_rad)):
        theta = q_rad[i] + theta_offsets[i]
        t_origin = np.eye(4)
        t_origin[:3, 3] = origins_mm[i]
        t_rot = np.eye(4)
        axis_local = axes[i]
        t_rot[:3, :3] = R.from_rotvec(axis_local * theta).as_matrix()
        T = T @ t_origin @ t_rot
    return T


def geometric_jacobian(origins_mm, axes, q_rad, theta_offsets, *, T_flange_to_tcp, frame="base", point="tcp"):
    """Compute a geometric Jacobian for a URDF-style revolute joint chain."""
    if frame not in {"base", "body"}:
        raise ValueError("frame must be 'base' or 'body'")
    if point not in {"tcp", "flange"}:
        raise ValueError("point must be 'tcp' or 'flange'")

    q_rad = np.asarray(q_rad, dtype=float)
    n = len(q_rad)
    J = np.zeros((6, n))
    T = np.eye(4)
    p_list = []
    z_list = []

    for i in range(n):
        t_origin = np.eye(4)
        t_origin[:3, 3] = origins_mm[i]
        T_joint = T @ t_origin
        axis_local = axes[i]
        axis_base = T_joint[:3, :3] @ axis_local
        axis_base = axis_base / np.linalg.norm(axis_base)
        p_list.append(T_joint[:3, 3].copy())
        z_list.append(axis_base)

        theta = q_rad[i] + theta_offsets[i]
        t_rot = np.eye(4)
        t_rot[:3, :3] = R.from_rotvec(axis_local * theta).as_matrix()
        T = T_joint @ t_rot

    T_point = T if point == "flange" else T @ T_flange_to_tcp
    p_n = T_point[:3, 3]

    for i in range(n):
        z_i = z_list[i]
        p_i = p_list[i]
        J[:3, i] = np.cross(z_i, p_n - p_i)
        J[3:, i] = z_i

    if frame == "base":
        return J

    R_0p = T_point[:3, :3]
    adjoint_rotation = np.block([
        [R_0p.T, np.zeros((3, 3))],
        [np.zeros((3, 3)), R_0p.T],
    ])
    return adjoint_rotation @ J
