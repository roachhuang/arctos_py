"""Robot kinematics analysis helpers."""

import numpy as np


def eigen_analysis(robot, q):
    """Perform eigenvalue analysis of robot Jacobian and inertia matrices."""
    J = robot.jacob0(q)
    M = robot.inertia(q)

    U, S, Vt = np.linalg.svd(J)
    eigvals_M, eigvecs_M = np.linalg.eig(M)

    return {
        "optimal_cartesian_dir": U[:, 0],
        "optimal_joint_dir": Vt[0, :],
        "min_inertia_dir": eigvecs_M[:, np.argmin(eigvals_M)],
        "sigma_min": S[-1],
        "condition": S[0] / S[-1] if S[-1] > 1e-12 else np.inf,
        "manipulability": np.prod(S),
    }


def jacobian_manipulability(J):
    """Return basic manipulability metrics derived directly from a Jacobian."""
    J = np.asarray(J, dtype=float)
    if J.size == 0:
        return 0.0, 0.0, 0.0, np.zeros((0,))

    _, S, Vt = np.linalg.svd(J)
    min_singular = float(np.min(S))
    max_singular = float(np.max(S))
    idx = int(np.argmin(S))
    weakest_joint_direction = Vt[idx] if Vt.size else np.zeros(J.shape[1])
    return min_singular, max_singular, float(np.prod(S)), weakest_joint_direction


def manipulability_gradient(robot, q):
    """Finite-difference gradient of manipulability with respect to joints."""
    eps = 1e-4
    grad = np.zeros(len(q))
    w0 = eigen_analysis(robot, q)["manipulability"]

    for i in range(len(q)):
        q2 = np.asarray(q, dtype=float).copy()
        q2[i] += eps
        w1 = eigen_analysis(robot, q2)["manipulability"]
        grad[i] = (w1 - w0) / eps
    return grad
