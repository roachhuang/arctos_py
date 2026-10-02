"""Tool and frame-transform helpers for robot arm models."""

import numpy as np


def default_flange_to_tcp(tool_length: float = 0.0) -> np.ndarray:
    """Return the URDF flange (Link_6_1 / tool_link) to TCP transform.

    The gripper approach axis is -y of the URDF flange frame (jaws span 28.8..74.5 mm
    along -y in the gripper meshes), so the TCP sits ``tool_length`` mm along -y.
    """
    return np.array(
        [[0, 0, 1, 0], [0, -1, 0, -tool_length], [1, 0, 0, 0], [0, 0, 0, 1]],
        dtype=float,
    )
