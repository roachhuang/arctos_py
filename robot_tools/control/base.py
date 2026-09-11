"""Base Controller Module

This module provides the base controller functionality for the small robot arm,
including hardware interface, basic motion commands, and analysis methods.

Classes:
    BaseController: Base controller class with common functionality
"""

import logging
import time
from typing import Any, Protocol, TYPE_CHECKING

import numpy as np
from numpy import ndarray
# from spatialmath import SE3
from robot_tools.models.arctos.hardware_interface import ArctosCanHardwareInterface
from robot_tools.models.arctos.profile import ARCTOS_6DOF_SPEC
from robot_tools.tasks.pick_place import compute_approach_pose as compute_task_approach_pose

if TYPE_CHECKING:
    from roboticstoolbox import DHRobot
else:
    DHRobot = Any

logger = logging.getLogger(__name__)


class HardwareInterface(Protocol):
    """Controller-facing hardware contract."""

    def connect(self) -> bool: ...
    def disconnect(self) -> None: ...
    def enable(self) -> None: ...
    def disable(self) -> None: ...
    def calibrate(self) -> None: ...
    def grab(self) -> None: ...
    def drop(self) -> None: ...
    def send2Arduino(self, cmd: dict) -> bool: ...


class BaseController:
    """Base controller for the small robot arm.

    This class provides common functionality for all controllers including
    hardware interface, basic motion commands, and analysis methods.

    Attributes:
        robot_rest_angles (tuple): Default rest position angles for the robot (radians)
        current_angles (tuple): Current joint angles of the robot (radians)
        robot: Robot model used for kinematics calculations
        conn (ArctosCanHardwareInterface): CAN hardware interface
    """

    def __init__(self, robot: DHRobot, conn: HardwareInterface | None = None):
        dof = ARCTOS_6DOF_SPEC.dof
        self.robot_init_angles = tuple([0.0] * dof)
        self.robot_rest_angles = tuple([0.0] * dof)
        self.current_angles = self.robot_rest_angles
        # industrial robots typically 100-10000hz (0.001-0.01s)
        # send2Arduino takes about 6-20ms, so 0.02 is appropiate
        self.dt = 0.02  # Default dt for the main control loop

        self.robot = robot
        self.conn = conn or ArctosCanHardwareInterface()  # h/w interface
        if not self.conn.connect():
            can_interface = getattr(self.conn, "can_interface", "<unknown>")
            raise RuntimeError(f"Failed to connect Arctos CAN interface on {can_interface}")

    # Path optimization methods moved to robot_tools.trajectory.path_optimizer
    # Use PathOptimizer class for trajectory optimization functionality

    def compute_approach_pose(self, T_cup, approach_vec_cup, offset=50):
        """Backward-compatible delegate for task-level approach planning."""
        return compute_task_approach_pose(T_cup, approach_vec_cup, offset=offset)

    def move_to_angles(self, j: tuple, header='g', ack=True, stream: bool = False) -> None:
        """Move the robot to specified joint angles in radians."""
        j_rad = tuple(float(v) for v in j)
        cmd = {
            "header": header,
            "joint_angle": tuple(np.degrees(j_rad)),
            "ack": ack,
            "stream": bool(stream),
        }
        if self.conn.send2Arduino(cmd):
            self.current_angles = j_rad
            return
        logger.warning("Rejected joint command; state not updated: %s", j_rad)

    def grab(self):
        """Activate the gripper to grab an object."""
        self.conn.grab()

    def drop(self):
        """Deactivate the gripper to release an object."""
        self.conn.drop()

    def enable(self):
        """Enable all motors on the robot arm."""
        self.conn.enable()

    def calibrate(self):
        """Calibrate the robot by homing all axes."""
        self.conn.calibrate()

    def disable(self):
        """Disable all motors on the robot arm."""
        self.conn.disable()

    def go_init(self):
        """Move the robot to its initial position."""
        self.move_to_angles(j=self.robot_init_angles, stream=True)

    def go_home(self, *, disconnect: bool = True, settle_time_s: float = 2.0):
        """Move the robot to its home/rest position and optionally disconnect."""
        print('gohome')
        self.move_to_angles(j=self.robot_rest_angles, ack=True, stream=True)
        if disconnect:
            time.sleep(max(0.0, float(settle_time_s)))
            self.conn.disconnect()
