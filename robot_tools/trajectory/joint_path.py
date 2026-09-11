"""Pure joint-space path helpers with minimal dependencies."""

import numpy as np


def generate_joint_path(start_angles, target_angles, max_step_size, max_steps=None):
    """Generate a linear joint-space path with a bounded per-joint step size."""
    start = np.asarray(start_angles, dtype=float)
    target = np.asarray(target_angles, dtype=float)
    diff = np.abs(target - start)
    max_diff = float(np.max(diff)) if diff.size else 0.0

    if max_steps is None:
        if max_step_size <= 0:
            raise ValueError("max_step_size must be positive")
        n_steps = max(5, int(max_diff / float(max_step_size)))
    else:
        n_steps = int(max_steps)

    return [tuple(start + (i / n_steps) * (target - start)) for i in range(n_steps + 1)]
