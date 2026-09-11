"""Velocity-control math helpers."""

import numpy as np


def clamp_norm(vec, max_norm):
    n = np.linalg.norm(vec)
    if n > max_norm:
        return vec * (max_norm / (n + 1e-9))
    return vec


def make_twist(error, Kp_pos=0.4, Kp_rot=0.8, v_max=40.0, w_max=0.4):
    """Map Cartesian pose error to a bounded twist command."""
    v = np.zeros(6)
    v[0:3] = Kp_pos * error[0:3]
    v[3:6] = Kp_rot * error[3:6]
    v[0:3] = clamp_norm(v[0:3], v_max)
    v[3:6] = clamp_norm(v[3:6], w_max)
    return v


def damped_pinv(J, lam=0.05):
    jt = J.T
    return jt @ np.linalg.inv(J @ jt + (lam**2) * np.eye(J.shape[0]))


def rotation_log(R):
    """Return SO(3) log-map as an axis-angle vector."""
    acos_input = (np.trace(R) - 1) / 2.0
    acos_input = np.clip(acos_input, -1, 1)
    theta = np.arccos(acos_input)

    if abs(theta) < 1e-6:
        return np.zeros(3)

    w_hat = (R - R.T) / (2 * np.sin(theta))
    return theta * np.array([w_hat[2, 1], w_hat[0, 2], w_hat[1, 0]])


def pose_error(T, Td):
    """Return 6D pose error [linear_mm, angular_rad]."""
    p = T[0:3, 3]
    pd = Td[0:3, 3]
    e_p = pd - p

    R = T[0:3, 0:3]
    Rd = Td[0:3, 0:3]

    R_err = R.T @ Rd
    e_w = rotation_log(R_err)

    return np.concatenate((e_p, e_w))
