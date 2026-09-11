"""Numerical inverse-kinematics helpers."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


def solve_bounded_ik(
    fk_func,
    T_target,
    q_min,
    q_max,
    *,
    q_hint=None,
    rng_seed=13,
    position_scale_mm=50.0,
    max_position_error_mm=20.0,
    max_orientation_error_deg=20.0,
):
    """Solve bounded numerical IK using multi-start least squares."""
    q_min = np.asarray(q_min, dtype=float)
    q_max = np.asarray(q_max, dtype=float)
    q_mid = 0.5 * (q_min + q_max)
    q_hint = np.clip(np.asarray(q_hint if q_hint is not None else q_mid, dtype=float), q_min, q_max)
    q_span = q_max - q_min

    rng = np.random.default_rng(rng_seed)
    q_seeds = [q_hint, q_mid, np.zeros_like(q_mid), q_min, q_max]
    q_seeds.extend(
        [
            np.clip(q_hint + 0.15 * q_span, q_min, q_max),
            np.clip(q_hint - 0.15 * q_span, q_min, q_max),
            np.clip(q_mid + 0.25 * q_span, q_min, q_max),
            np.clip(q_mid - 0.25 * q_span, q_min, q_max),
        ]
    )
    for _ in range(16):
        q_seeds.append(rng.uniform(q_min, q_max))

    r_des = T_target[:3, :3]
    p_des = T_target[:3, 3]

    def objective(q_rad):
        t_cur = fk_func(q_rad)
        p_err = (t_cur[:3, 3] - p_des) / position_scale_mm
        r_cur = t_cur[:3, :3]
        r_err_mat = r_cur.T @ r_des
        r_err = R.from_matrix(r_err_mat).as_rotvec()
        return np.hstack((p_err, r_err))

    best = None
    best_cost = np.inf
    for seed in q_seeds:
        res = least_squares(
            objective,
            x0=np.clip(seed, q_min, q_max),
            bounds=(q_min, q_max),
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

    refine = least_squares(
        objective,
        x0=np.clip(best.x, q_min, q_max),
        bounds=(q_min, q_max),
        method="trf",
        max_nfev=800,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    q_sol = np.clip(refine.x if refine.cost <= best_cost else best.x, q_min, q_max)
    t_sol = fk_func(q_sol)
    pos_err_mm = np.linalg.norm(t_sol[:3, 3] - T_target[:3, 3])
    ori_err_deg = np.degrees(np.linalg.norm(R.from_matrix(t_sol[:3, :3].T @ T_target[:3, :3]).as_rotvec()))
    if pos_err_mm > max_position_error_mm or ori_err_deg > max_orientation_error_deg:
        return None
    return np.round(q_sol, decimals=6)
