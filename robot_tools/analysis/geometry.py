"""Geometry and point-cloud analysis helpers."""

import numpy as np

from robot_tools.tasks.pick_place import compute_approach_pose


def compute_pca(points):
    """Compute principal axes of a 3D point cloud."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if len(points) < 3:
        raise ValueError("points must contain at least three samples")

    centroid = np.mean(points, axis=0)
    centered = points - centroid
    covariance = centered.T @ centered / len(points)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    axis_1 = eigenvectors[:, 0]
    axis_2 = eigenvectors[:, 1]
    axis_3 = eigenvectors[:, 2]
    if axis_3[2] < 0:
        axis_3 = -axis_3
    return {
        "centroid": centroid,
        "centeroid": centroid,
        "eigenvalues": eigenvalues,
        "longest dimension": axis_1,
        "medium dimension": axis_2,
        "smallest dimension": axis_3,
    }
