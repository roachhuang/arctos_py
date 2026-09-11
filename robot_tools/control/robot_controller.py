"""Legacy combined controller facade.

This wrapper preserves the old "single controller object" API while keeping
the concrete implementations split by responsibility.
"""

from __future__ import annotations

import numpy as np

from robot_tools.models.arctos.profile import ARCTOS_6DOF_SPEC

from .base import BaseController, HardwareInterface
from .position import PositionController
from .velocity import VelocityController


class RobotController(PositionController, VelocityController):
    """Compatibility facade exposing both position and velocity methods."""

    def __init__(
        self,
        robot,
        conn: HardwareInterface | None = None,
        max_joint_vel_deg_s: float | None = None,
    ):
        BaseController.__init__(self, robot, conn=conn)

        self.position_tolerance = np.radians(0.1)
        self.max_step_size = np.radians(5.0)

        dof = ARCTOS_6DOF_SPEC.dof
        max_joint_vel_deg = (
            ARCTOS_6DOF_SPEC.default_joint_velocity_deg_s
            if max_joint_vel_deg_s is None
            else float(max_joint_vel_deg_s)
        )
        max_joint_vel_rad = np.radians(max_joint_vel_deg)
        self.joint_limits = {
            "vel": [max_joint_vel_rad] * dof,
            "acc": [2.0] * dof,
            "jerk": [10] * dof,
        }
        self.max_q_dot_rad = np.array(self.joint_limits["vel"], dtype=float)
        self._q_dot_prev = np.zeros(dof)
        self._last_saturation_ratio = 0.0
        self.dls_epsilon = 0.01
        self.manipulability_threshold = 0.01
