"""Position Controller Module

This module provides position control functionality for the small robot arm,
including point-to-point motion, trajectory following, and path optimization.

Classes:
    PositionController: Position controller for the robot arm
"""

import numpy as np
from .base import BaseController, HardwareInterface
from robot_tools.planning.joint_paths import generate_joint_path


class PositionController(BaseController):
    """Position controller for the small robot arm.

    This class provides position control methods including point-to-point motion,
    trajectory following, and path optimization with manipulability considerations.
    """

    def __init__(self, robot, conn: HardwareInterface | None = None):
        super().__init__(robot, conn=conn)

        # Position controller parameters
        self.position_tolerance = np.radians(0.1)  # radians
        self.max_step_size = np.radians(5.0)  # radians per step

    def move_to_pose(self, target_pose, optimize_path=True):
        """Move to a target Cartesian pose.

        Args:
            target_pose: 6D pose [x, y, z, rx, ry, rz]
            optimize_path: Whether to optimize the path for manipulability
        """
        # Convert pose to transformation matrix
        T_target = self.robot.convert_p_dc_to_tcp(target_pose)

        # Solve inverse kinematics
        target_angles = self.robot.ik_tcp(T_target)

        # Move to joint angles
        self.move_to_joint_angles(target_angles, optimize_path=optimize_path)

    def move_to_joint_angles(self, target_angles, optimize_path=True):
        """Move to target joint angles with optional path optimization.

        Args:
            target_angles: Target joint angles in radians
            optimize_path: Whether to optimize the path for manipulability
        """
        target_angles = np.array(target_angles, dtype=float)
        current_angles = np.array(self.current_angles, dtype=float)

        # Calculate path
        path_rad = generate_joint_path(current_angles, target_angles, self.max_step_size)

        if optimize_path:
            # Optimize for manipulability
            path_rad_opt = self.optimize_manipulability_path(path_rad, min_manipulability=0.05)

            # Optimize for energy efficiency
            if len(path_rad_opt) > 0:
                M = self.robot.inertia(path_rad_opt[-1])
                eigvals, eigvecs = np.linalg.eig(M)
                easy_direction = eigvecs[:, np.argmin(eigvals)]
                path_rad_final = self.align_path_to_vector(path_rad_opt, easy_direction, strength=0.3)
            else:
                path_rad_final = path_rad_opt

            path_rad = path_rad_final

        # Execute path
        for angles_rad in path_rad:
            self.move_to_angles(tuple(angles_rad), header='g', ack=True)

    def follow_trajectory(self, waypoints, optimize_path=True):
        """Follow a trajectory defined by multiple waypoints.

        Args:
            waypoints: List of 6D poses [x, y, z, rx, ry, rz]
            optimize_path: Whether to optimize each segment for manipulability
        """
        for i, waypoint in enumerate(waypoints):
            print(f"Moving to waypoint {i+1}/{len(waypoints)}")
            self.move_to_pose(waypoint, optimize_path=optimize_path)

    def follow_joint_trajectory(self, joint_waypoints, optimize_path=True):
        """Follow a trajectory defined by joint angle waypoints.

        Args:
            joint_waypoints: List of joint angle tuples in radians
            optimize_path: Whether to optimize each segment for manipulability
        """
        for i, waypoint in enumerate(joint_waypoints):
            print(f"Moving to joint waypoint {i+1}/{len(joint_waypoints)}")
            self.move_to_joint_angles(waypoint, optimize_path=optimize_path)

    def is_at_target(self, target_angles):
        """Check if robot is at target position within tolerance."""
        current = np.array(self.current_angles, dtype=float)
        target = np.array(target_angles, dtype=float)
        error = np.abs(target - current)
        return np.all(error < self.position_tolerance)
