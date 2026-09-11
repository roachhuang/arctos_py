"""Analysis utilities for robot kinematics and perception geometry."""

from .geometry import compute_approach_pose, compute_pca
from .kinematics import eigen_analysis, jacobian_manipulability, manipulability_gradient

__all__ = [
    "compute_approach_pose",
    "compute_pca",
    "eigen_analysis",
    "jacobian_manipulability",
    "manipulability_gradient",
]
