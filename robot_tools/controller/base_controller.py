"""Base Controller Module

This module provides the base controller functionality for the small robot arm,
including hardware interface, basic motion commands, and analysis methods.

Classes:
    BaseController: Base controller class with common functionality
"""

import logging
from typing import Any, Protocol, TYPE_CHECKING

import numpy as np
from numpy import ndarray
# from spatialmath import SE3
from robot_tools.arctos.profile import ARCTOS_6DOF_SPEC
from robot_tools.arctos.hardware_interface import ArctosCanHardwareInterface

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
            raise RuntimeError("Failed to connect Arctos CAN interface")

    # Path optimization methods moved to robot_tools.trajectory.path_optimizer
    # Use PathOptimizer class for trajectory optimization functionality

    def compute_approach_pose(self, T_cup, approach_vec_cup, offset=50):
        """Compute an approach pose with a specified offset from the target."""
        R_cup = T_cup[0:3, 0:3]
        p_cup = T_cup[0:3, 3]
        approach_vec_base = R_cup @ approach_vec_cup
        p_tcp = p_cup + offset * approach_vec_base
        z_tcp = -approach_vec_base

        world_up = np.array([0, 0, 1])
        x_tcp = np.cross(world_up, z_tcp)
        if np.linalg.norm(x_tcp) < 1e-3:
            world_up = np.array([0, 1, 0])
            x_tcp = np.cross(world_up, z_tcp)
        x_tcp /= np.linalg.norm(x_tcp)
        y_tcp = np.cross(z_tcp, x_tcp)

        R_tcp = np.column_stack((x_tcp, y_tcp, z_tcp))
        T_tcp = np.eye(4)
        T_tcp[0:3, 0:3] = R_tcp
        T_tcp[0:3, 3] = p_tcp

        return T_tcp

    def move_to_angles(self, j: tuple, header='g', ack=True) -> None:
        """Move the robot to specified joint angles in radians."""
        j_rad = tuple(float(v) for v in j)
        cmd = {"header": header, "joint_angle": tuple(np.degrees(j_rad)), "ack": ack}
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
        self.move_to_angles(j=self.robot_init_angles)

    def go_home(self):
        """Move the robot to its home/rest position and disconnect."""
        print('gohome')
        self.move_to_angles(j=self.robot_rest_angles)
        self.conn.disconnect()
