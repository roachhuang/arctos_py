"""Tool and frame-transform helpers for robot arm models."""

import numpy as np


def default_flange_to_tcp(tool_length=0.0):
    """Return the default flange-to-TCP transform used by the arm model."""
    return np.array(
        [[0, 0, 1, 0], [0, -1, 0, 0], [1, 0, 0, tool_length], [0, 0, 0, 1]],
        dtype=float,
    )
