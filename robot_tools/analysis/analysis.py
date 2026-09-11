"""Backward-compatible re-export module for legacy analysis imports."""

from .geometry import compute_approach_pose, compute_pca
from .kinematics import eigen_analysis, jacobian_manipulability, manipulability_gradient

__all__ = [
    "compute_approach_pose",
    "compute_pca",
    "eigen_analysis",
    "jacobian_manipulability",
    "manipulability_gradient",
]
