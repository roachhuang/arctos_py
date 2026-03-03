"""Velocity Controller Module

This module provides velocity control functionality for the small robot arm,
including joint-space and Cartesian-space velocity control with smoothing.

Classes:
    VelocityController: Velocity controller for the robot arm
"""

import time
import logging
from typing import Callable, Dict, List
import numpy as np
from numpy import ndarray
from robot_tools.arctos.profile import ARCTOS_6DOF_SPEC

# from robot_tools.trajectory.path_optimizer import PathOptimizer
from .base_controller import BaseController
from .base_controller import HardwareInterface

logger = logging.getLogger(__name__)

class VelocityController(BaseController):
    """Velocity controller for the small robot arm.

    This class provides velocity control methods including joint-space and
    Cartesian-space velocity control with advanced smoothing and singularity handling.
    """

    def __init__(
        self,
        robot,
        conn: HardwareInterface | None = None,
        max_joint_vel_deg_s: float | None = None,
    ):
        super().__init__(robot, conn=conn)
        dof = ARCTOS_6DOF_SPEC.dof
        max_joint_vel_deg = (
            ARCTOS_6DOF_SPEC.default_joint_velocity_deg_s
            if max_joint_vel_deg_s is None
            else float(max_joint_vel_deg_s)
        )
        max_joint_vel_rad = np.radians(max_joint_vel_deg)
        self.joint_limits: Dict[str, List[float]] = {
        'vel': [max_joint_vel_rad] * dof,  # Max velocity per joint
        'acc': [2.0] * dof,                # Max acceleration: 2.0 rad/s²
        'jerk': [10] * dof,                # Max jerk: 10 rad/s³ (higher = snappier motion)
        }

        # Joint Velocity Controller parameters
        self.max_q_dot_rad = np.array(self.joint_limits['vel'], dtype=float)
        self._q_dot_prev = np.zeros(dof)  # Internal state for smoothing
        self._last_saturation_ratio = 0.0

        # End-Effector Velocity Controller parameters
        self.dls_epsilon = 0.01  # Damping factor for DLS
        self.manipulability_threshold = 0.01  # Minimum manipulability threshold

    def _rotation_base_from_current(self, q_rad: ndarray) -> ndarray:
        """Return end-effector rotation matrix w.r.t. base for current joint angles."""
        if hasattr(self.robot, "fk"):
            t_now = self.robot.fk(q_rad)
            return np.asarray(t_now[:3, :3], dtype=float)
        if hasattr(self.robot, "fkine"):
            t_now = self.robot.fkine(q_rad)
            t_arr = t_now.A if hasattr(t_now, "A") else np.asarray(t_now, dtype=float)
            return np.asarray(t_arr[:3, :3], dtype=float)
        raise AttributeError("Robot model must implement fk() or fkine() for tool-frame twists.")

    def _twist_to_base(self, x_dot: ndarray, q_rad: ndarray, frame: str) -> ndarray:
        """Map 6D Cartesian twist from requested frame to base frame."""
        frame_lc = frame.lower()
        x_dot = np.asarray(x_dot, dtype=float).reshape(6)
        if frame_lc == "base":
            return x_dot
        if frame_lc == "tool":
            r_0e = self._rotation_base_from_current(q_rad)
            v = r_0e @ x_dot[:3]
            w = r_0e @ x_dot[3:]
            return np.hstack((v, w))
        raise ValueError(f"Unsupported frame '{frame}'. Expected 'base' or 'tool'.")

    def _smooth_q_dot(self, q_dot_raw: ndarray):
        """Smooth joint velocity using time-optimal scaling and adaptive EMA.

        Args:
            q_dot_raw (ndarray): Raw joint velocities in radians/s.

        Returns:
            ndarray: Smoothed joint velocities in radians/s.
        """

        # Numerical safety: handle NaN or invalid inputs
        if np.any(np.isnan(q_dot_raw)) or np.any(np.isnan(self.max_q_dot_rad)):
            return self._q_dot_prev  # Return previous velocity to avoid crashes

        # Time-optimal scaling: scale velocity if any joint exceeds limit
        max_ratios = np.abs(q_dot_raw / np.atleast_1d(self.max_q_dot_rad))
        scaling = 1.0 / np.max(max_ratios) if np.any(max_ratios > 1.0) else 1.0
        self._last_saturation_ratio = float(np.max(max_ratios))
        q_dot_scaled = q_dot_raw * scaling

        # Adaptive smoothing: higher speeds -> lower alpha -> more smoothing
        max_q_dot = np.max(np.atleast_1d(self.max_q_dot_rad))
        speed_ratio = np.linalg.norm(q_dot_scaled) / max_q_dot if max_q_dot > 1e-6 else 0.0
        # Sigmoid smoothing schedule.
        alpha = np.clip(0.5 / (1 + np.exp(5 * (speed_ratio - 0.5))), 0.1, 0.9)
        alpha_scaled = 1 - (1 - alpha) ** (self.dt / 0.005)  # Adjust for dt

        # Exponential smoothing (EMA filter)
        q_dot = alpha_scaled * q_dot_scaled + (1 - alpha_scaled) * self._q_dot_prev
        self._q_dot_prev = q_dot
        return q_dot


    def joint_space_vel_ctrl(self, q_dot_func: Callable[[float], ndarray], duration: float):
        """Apply joint velocity control.

        Args:
            q_dot_func (callable): Function that returns 6D joint velocity at time t.
            duration (float): Duration to run control.
        """
        q_rad = np.array(self.current_angles, dtype=float)
        n_steps = int(duration / self.dt)
        self._q_dot_prev = np.zeros_like(self._q_dot_prev)
        start_time = time.perf_counter()

        for i in range(n_steps):
            t = i * self.dt
            try:
                q_dot_raw = q_dot_func(t)
                q_dot = self._smooth_q_dot(q_dot_raw)

                # Integrate velocity to get new joint positions
                q_rad += q_dot * self.dt

                self.move_to_angles(q_rad, header='g', ack=True)

                # Time sync
                next_time = start_time + (i + 1) * self.dt
                time.sleep(max(0, next_time - time.perf_counter()))
            except Exception as e:
                print(f"Error in joint space velocity control at step {i}: {e}")
                break

    def cartesian_space_vel_ctrl(
        self,
        x_dot_func: Callable[[float], ndarray],
        duration: float,
        frame: str = "base",
    ):
        """Velocity control with proper error handling and smoothing.

        Args:
            x_dot_func (callable): Function returning 6D velocity vector in (mm/s, rad/s)
            duration (float): Duration to run control
            frame (str): Twist frame, either 'base' or 'tool'
        """

        n_steps = int(duration / self.dt)
        self._q_dot_prev = np.zeros_like(self._q_dot_prev)
        start_time = time.perf_counter()

        for i in range(n_steps):
            t = i * self.dt
            try:
                # close loop
                q_rad = np.array(self.current_angles, dtype=float)
                J = self.robot.jacob0(q_rad)

                # Damped Least Squares Inverse for singularity avoidance
                JT = J.T
                U, S, Vt = np.linalg.svd(J)
                svd_data = {'U': U, 'S': S}

                '''
                manipulability = np.prod(S)
                if manipulability < self.manipulability_threshold:
                    # Add null-space motion or increase damping
                    print(f"Manipulability Measure: {manipulability:.4f}")

                # 3. Principal Directions of Manipulability (U matrix columns)
                # U[:, 0] is the direction of easiest motion (largest singular value)
                # U[:, -1] is the direction of hardest motion (smallest singular value)
                print(f"Direction of Easiest Motion (Task Space): {U[:, 0]}")
                print(f"Direction of Hardest Motion (Task Space): {U[:, -1]}")
                '''
                # fixed-threshold damping
                # sigma_min = np.min(S)
                # epsilon = self.dls_epsilon
                # lambda_sq = (epsilon**2) if sigma_min > epsilon else (epsilon**2 + (1 - (sigma_min / epsilon)**2))
                # J_dls = JT @ np.linalg.inv(J @ JT + lambda_sq * np.eye(6))

                # Dynamic Damping Adjustment Based on Manipulability
                w = np.prod(S)  # Manipulability index
                w_max = 0.01     # Tune (0.01-0.1)based on your arm’s nominal configuration
                lambda_max = 0.1  # Maximum damping
                lambda_sq = (lambda_max**2) * (1 - np.clip(w / w_max, 0, 1))**2

                # Ensure minimum damping to avoid numerical issues
                lambda_sq = max(lambda_sq, 1e-4)  # Prevent excessive damping

                # Damped Least Squares inverse
                JT = J.T
                JJT = J @ JT
                JJT_damped = JJT + lambda_sq * np.eye(6)
                # Robust matrix inversion
                try:
                    J_dls = JT @ np.linalg.pinv(JJT_damped)  # Use pinv for stability
                except np.linalg.LinAlgError:
                    print("Matrix inversion failed, using fallback damping")
                    J_dls = JT @ np.linalg.pinv(JJT + 0.01 * np.eye(6))

                # Compute joint velocities
                x_dot = self._twist_to_base(x_dot_func(t), q_rad, frame)
                # Option 1: Use optimizer (recommended), but this will reshpae circular motion!!!
                # q_dot_raw = analyzer.optimize_cartesian_velocity(x_dot, svd_data=svd_data)
                # Option 2: Use DLS (original method)
                q_dot_raw = J_dls @ x_dot
                q_dot = self._smooth_q_dot(q_dot_raw)
                q_rad += q_dot * self.dt    # integral (q_dot to q)
                self.move_to_angles(q_rad, header='g', ack=True)

                # Debug prints
                if i % max(1, int(1.0 / self.dt)) == 0:
                    logger.debug(
                        "cartesian ctrl t=%.2fs w=%.6f lambda_sq=%.6f j_dls_norm=%.6f s_min=%.6f sat=%.2f",
                        t,
                        w,
                        lambda_sq,
                        np.linalg.norm(J_dls),
                        float(np.min(S)),
                        self._last_saturation_ratio,
                    )

                # Fixed time synchronization
                next_time = start_time + (i + 1) * self.dt
                time.sleep(max(0, next_time - time.perf_counter()))
            except Exception as e:
                print(f"Error in cartesian space velocity control at step {i}: {e}")
                break

    def get_optimal_directions(self, U, Vt):
        return {
            'easiest_cartesian_motion': U[:, 0],      # Direction requiring least joint effort
            'hardest_cartesian_motion': U[:, -1],     # Direction requiring most joint effort
            'most_effective_joint': Vt[0, :],        # Joint combination with max end-effector effect
            'least_effective_joint': Vt[-1, :]       # Joint combination with min end-effector effect
        }

    def force_analysis(self, desired_force, q):
        if hasattr(self.robot, "compute_jacobian"):
            J = self.robot.compute_jacobian(q)
        elif hasattr(self.robot, "jacob0"):
            J = self.robot.jacob0(q)
        else:
            raise AttributeError("Robot model must implement compute_jacobian() or jacob0()")
        U, S, Vt = np.linalg.svd(J)

        # Required joint torques for desired end-effector force
        tau_required = J.T @ desired_force

        # Force amplification in each direction
        force_amplification = 1.0 / S  # Higher singular values = easier force generation

        return {
            'joint_torques': tau_required,
            'force_difficulty': force_amplification,
            'hardest_force_direction': U[:, -1]  # Direction hardest to generate force
        }

    def adaptive_control_gains(self, S):
        # Higher gains for well-conditioned directions
        position_gains = S * 100  # Scale with singular values
        velocity_gains = np.sqrt(S) * 20

        return np.diag(position_gains), np.diag(velocity_gains)

    def analyze_singularities(self, S, Vt):
        # Detect near-singularities
        condition_number = S[0] / S[-1]
        if condition_number > 100:
            return "Near singularity - avoid this pose"

        # Find null space (lost DOF directions)
        null_directions = Vt[S < 0.01]  # Joint directions that don't move end-effector
        return null_directions
