"""Cartesian Space Velocity Control Template

This template demonstrates best practices for implementing Cartesian space velocity control
on a robot arm. Cartesian space control allows specifying desired end-effector velocities
in terms of linear and angular velocity components.

Key Concepts:
    - Jacobian: Maps joint velocities to end-effector velocities: x_dot = J @ q_dot
    - Inverse Jacobian: Maps end-effector velocities to joint commands: q_dot = J^-1 @ x_dot
    - Twist: 6D velocity vector [vx, vy, vz, wx, wy, wz] in (mm/s, rad/s)
    - Frames: Control can be specified in 'base' or 'tool' coordinate frames
    - Damping: Prevents singularities and numerical instability

Author: Template
Date: 2026
"""

import time
import numpy as np
from numpy import ndarray
from typing import Callable
import logging

logger = logging.getLogger(__name__)


class CartesianVelocityController:
    """Template for Cartesian space velocity control.

    This class implements Cartesian velocity control using Jacobian-based kinematics,
    including singularity avoidance and smoothing strategies.

    Attributes:
        robot: Robot kinematic model with jacob0() and fk() methods
        dt (float): Control loop time step in seconds (default: 0.02s = 50Hz)
        tool_frame (bool): If True, velocities are in tool frame; else in base frame
    """

    def __init__(self, robot, dt: float = 0.02):
        """Initialize the Cartesian velocity controller.

        Args:
            robot: Robot model with jacob0(q) and fk(angles) methods
            dt (float): Control time step in seconds
        """
        self.robot = robot
        self.dt = dt
        self.current_q_rad = np.zeros(6)  # Current joint angles in radians
        
        # Damping parameters for singularity avoidance
        self.dls_epsilon = 0.01           # Damping factor
        self.dls_dynamic = True           # Use dynamic damping based on manipulability
        self.manipulability_threshold = 0.01
        
    # ========== CORE METHODS ==========

    def get_jacobian(self, q_rad: ndarray) -> ndarray:
        """Get the Jacobian matrix at current joint configuration.

        The Jacobian (6x6 for 6-DOF) maps joint velocities to end-effector velocities:
            x_dot = J(q) @ q_dot

        Args:
            q_rad (ndarray): Joint angles in radians, shape (6,)

        Returns:
            ndarray: Jacobian matrix, shape (6, 6)
        """
        return self.robot.jacob0(q_rad)

    def get_end_effector_pose(self, q_rad: ndarray) -> ndarray:
        """Get the 4x4 homogeneous transformation matrix of the end-effector.

        Args:
            q_rad (ndarray): Joint angles in radians

        Returns:
            ndarray: 4x4 transformation matrix T = [R | p; 0 0 0 1]
                    where R is 3x3 rotation and p is 3x1 position
        """
        # Convert radians to degrees if robot expects degrees
        q_deg = np.degrees(q_rad)
        T = self.robot.fk(tuple(q_deg))
        return np.asarray(T, dtype=float)

    def map_twist_to_base_frame(
        self, x_dot_requested: ndarray, q_rad: ndarray, frame: str = "base"
    ) -> ndarray:
        """Map a twist command from tool frame to base frame if needed.

        Args:
            x_dot_requested (ndarray): 6D twist [vx, vy, vz, wx, wy, wz]
            q_rad (ndarray): Current joint angles in radians
            frame (str): Either 'base' or 'tool'

        Returns:
            ndarray: 6D twist in base frame coordinates
        """
        x_dot = np.asarray(x_dot_requested, dtype=float).reshape(6)

        if frame.lower() == "base":
            # Already in base frame
            return x_dot

        if frame.lower() == "tool":
            # Transform from tool frame to base frame using rotation matrix
            T = self.get_end_effector_pose(q_rad)
            R_base_tool = T[:3, :3]  # Rotation matrix from base to tool

            # Transform linear and angular velocities
            v_base = R_base_tool @ x_dot[:3]      # Linear velocity
            w_base = R_base_tool @ x_dot[3:]      # Angular velocity
            return np.hstack((v_base, w_base))

        raise ValueError(f"Unsupported frame '{frame}'. Use 'base' or 'tool'.")

    # ========== JACOBIAN INVERSE METHODS ==========

    def jacobian_pseudoinverse(self, J: ndarray) -> ndarray:
        """Compute Jacobian pseudoinverse using SVD.

        This is the simplest approach: q_dot = pinv(J) @ x_dot

        Pros: Simple, works near singularities
        Cons: Can produce large joint velocities near singularities

        Args:
            J (ndarray): 6x6 Jacobian matrix

        Returns:
            ndarray: Pseudoinverse of J, shape (6, 6)
        """
        return np.linalg.pinv(J)

    def jacobian_damped_least_squares(
        self, J: ndarray, lambda_sq: float = 0.01
    ) -> ndarray:
        """Compute Damped Least Squares (DLS) inverse.

        DLS adds damping to condition the problem:
            J_DLS = J^T @ (J @ J^T + λ^2 * I)^-1

        The damping factor λ controls the trade-off:
        - Small λ: Similar to pseudoinverse (less damping)
        - Large λ: More stable but reduced end-effector accuracy

        Args:
            J (ndarray): 6x6 Jacobian matrix
            lambda_sq (float): Damping coefficient (λ^2)

        Returns:
            ndarray: DLS inverse of J
        """
        JT = J.T
        JJT = J @ JT
        JJT_damped = JJT + lambda_sq * np.eye(6)

        try:
            J_dls = JT @ np.linalg.pinv(JJT_damped)
            return J_dls
        except np.linalg.LinAlgError:
            logger.warning("DLS inversion failed, falling back to larger damping")
            JJT_damped = JJT + 0.1 * np.eye(6)
            return JT @ np.linalg.pinv(JJT_damped)

    def jacobian_damped_least_squares_adaptive(
        self, J: ndarray, w_max: float = 0.05, lambda_max: float = 0.1
    ) -> ndarray:
        """Compute adaptive DLS inverse based on manipulability.

        When the robot is near a singularity (low manipulability), increase damping.
        When far from singularities (high manipulability), reduce damping.

        Args:
            J (ndarray): 6x6 Jacobian matrix
            w_max (float): Expected maximum manipulability (tune based on your arm)
            lambda_max (float): Maximum damping value

        Returns:
            ndarray: Adaptive DLS inverse of J
        """
        # Compute singular values
        U, S, Vt = np.linalg.svd(J)
        
        # Manipulability index (product of singular values)
        w = np.prod(S)
        
        # Dynamic damping: increases as manipulability decreases
        w_normalized = np.clip(w / w_max, 0.0, 1.0)
        lambda_sq = (lambda_max ** 2) * (1.0 - w_normalized) ** 2
        
        # Ensure minimum damping for numerical stability
        lambda_sq = max(lambda_sq, 1e-4)
        
        return self.jacobian_damped_least_squares(J, lambda_sq)

    # ========== VELOCITY CONTROL IMPLEMENTATIONS ==========

    def cartesian_vel_ctrl_simple(
        self,
        x_dot_func: Callable[[float], ndarray],
        duration: float,
        frame: str = "base",
        q_init: ndarray = None,
    ) -> None:
        """Simple Cartesian velocity control using pseudoinverse.

        This is the simplest implementation: q_dot = pinv(J) @ x_dot

        Example usage:
            >>> controller.cartesian_vel_ctrl_simple(
            ...     x_dot_func=lambda t: np.array([10, 0, 0, 0, 0, 0]),  # +X in mm/s
            ...     duration=5.0,
            ...     frame="base"
            ... )

        Args:
            x_dot_func (callable): Function(t) returning desired 6D twist
            duration (float): Control duration in seconds
            frame (str): 'base' or 'tool' frame
            q_init (ndarray): Initial joint angles in radians (if None, uses current)
        """
        if q_init is None:
            q = np.copy(self.current_q_rad)
        else:
            q = np.asarray(q_init, dtype=float)

        n_steps = int(duration / self.dt)
        start_time = time.perf_counter()

        logger.info(f"Starting simple Cartesian velocity control for {duration}s")

        for step in range(n_steps):
            t = step * self.dt

            try:
                # Get desired Cartesian velocity
                x_dot_desired = x_dot_func(t)
                x_dot = self.map_twist_to_base_frame(x_dot_desired, q, frame)

                # Compute Jacobian at current configuration
                J = self.get_jacobian(q)

                # Compute joint velocity using pseudoinverse
                J_pinv = self.jacobian_pseudoinverse(J)
                q_dot = J_pinv @ x_dot

                # Integrate to get new joint angles
                q += q_dot * self.dt

                # Update current state (or send to hardware)
                self.current_q_rad = q
                # hardware.send_joint_command(np.degrees(q))

                # Time synchronization
                elapsed = time.perf_counter() - start_time
                target_time = (step + 1) * self.dt
                sleep_time = target_time - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            except np.linalg.LinAlgError as e:
                logger.error(f"Jacobian singular at step {step}: {e}")
                break
            except Exception as e:
                logger.error(f"Error at step {step}: {e}")
                break

        logger.info("Simple Cartesian velocity control completed")

    def cartesian_vel_ctrl_damped(
        self,
        x_dot_func: Callable[[float], ndarray],
        duration: float,
        frame: str = "base",
        lambda_sq: float = 0.01,
        q_init: ndarray = None,
    ) -> None:
        """Cartesian velocity control with fixed damped least squares.

        This adds damping to improve numerical stability near singularities.

        Example usage:
            >>> controller.cartesian_vel_ctrl_damped(
            ...     x_dot_func=lambda t: np.array([20, 0, 0, 0, 0, 0]),
            ...     duration=10.0,
            ...     frame="base",
            ...     lambda_sq=0.01  # Damping coefficient
            ... )

        Args:
            x_dot_func (callable): Function(t) returning desired 6D twist
            duration (float): Control duration in seconds
            frame (str): 'base' or 'tool' frame
            lambda_sq (float): Damping coefficient (λ^2), recommend 0.001-0.1
            q_init (ndarray): Initial joint angles in radians
        """
        if q_init is None:
            q = np.copy(self.current_q_rad)
        else:
            q = np.asarray(q_init, dtype=float)

        n_steps = int(duration / self.dt)
        start_time = time.perf_counter()

        logger.info(f"Starting damped Cartesian velocity control (λ²={lambda_sq})")

        for step in range(n_steps):
            t = step * self.dt

            try:
                x_dot_desired = x_dot_func(t)
                x_dot = self.map_twist_to_base_frame(x_dot_desired, q, frame)

                J = self.get_jacobian(q)
                J_dls = self.jacobian_damped_least_squares(J, lambda_sq)
                q_dot = J_dls @ x_dot

                q += q_dot * self.dt
                self.current_q_rad = q

                if step % 50 == 0:
                    logger.debug(f"Step {step}: ||q_dot||={np.linalg.norm(q_dot):.4f}")

                elapsed = time.perf_counter() - start_time
                target_time = (step + 1) * self.dt
                sleep_time = target_time - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            except Exception as e:
                logger.error(f"Error at step {step}: {e}")
                break

        logger.info("Damped Cartesian velocity control completed")

    def cartesian_vel_ctrl_adaptive(
        self,
        x_dot_func: Callable[[float], ndarray],
        duration: float,
        frame: str = "base",
        q_init: ndarray = None,
    ) -> None:
        """Cartesian velocity control with adaptive damping based on manipulability.

        The damping is automatically adjusted based on how close the robot is to
        a singularity. This provides a good balance between accuracy and stability.

        Example usage - circular motion:
            >>> def circle_motion(t):
            ...     radius = 100  # mm
            ...     period = 10   # seconds
            ...     x = radius * np.cos(2*np.pi*t/period)
            ...     y = radius * np.sin(2*np.pi*t/period)
            ...     return np.array([x, y, 0, 0, 0, 0])
            >>> controller.cartesian_vel_ctrl_adaptive(
            ...     x_dot_func=circle_motion,
            ...     duration=10.0,
            ...     frame="base"
            ... )

        Args:
            x_dot_func (callable): Function(t) returning desired 6D twist (mm/s, rad/s)
            duration (float): Control duration in seconds
            frame (str): 'base' or 'tool' frame
            q_init (ndarray): Initial joint angles in radians
        """
        if q_init is None:
            q = np.copy(self.current_q_rad)
        else:
            q = np.asarray(q_init, dtype=float)

        n_steps = int(duration / self.dt)
        start_time = time.perf_counter()

        logger.info("Starting adaptive Cartesian velocity control")

        for step in range(n_steps):
            t = step * self.dt

            try:
                x_dot_desired = x_dot_func(t)
                x_dot = self.map_twist_to_base_frame(x_dot_desired, q, frame)

                J = self.get_jacobian(q)
                J_dls = self.jacobian_damped_least_squares_adaptive(J)
                q_dot = J_dls @ x_dot

                q += q_dot * self.dt
                self.current_q_rad = q

                if step % 50 == 0:
                    U, S, _ = np.linalg.svd(J)
                    manipulability = np.prod(S)
                    cond_num = S[0] / S[-1]
                    logger.debug(
                        f"Step {step}: w={manipulability:.6f}, cond(J)={cond_num:.2e}"
                    )

                elapsed = time.perf_counter() - start_time
                target_time = (step + 1) * self.dt
                sleep_time = target_time - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

            except Exception as e:
                logger.error(f"Error at step {step}: {e}")
                break

        logger.info("Adaptive Cartesian velocity control completed")

    # ========== ANALYSIS AND DIAGNOSTICS ==========

    def analyze_jacobian(self, q_rad: ndarray) -> dict:
        """Analyze the Jacobian at a given configuration.

        Returns information useful for understanding robot manipulability
        and detecting singularities.

        Args:
            q_rad (ndarray): Joint angles in radians

        Returns:
            dict: Analysis results including:
                - 'manipulability': Product of singular values
                - 'condition_number': Ratio of largest to smallest singular value
                - 'smallest_singular_value': Minimum singular value
                - 'singular_values': All singular values
                - 'is_singular': Boolean indicating near-singularity
        """
        J = self.get_jacobian(q_rad)
        U, S, Vt = np.linalg.svd(J)

        manipulability = np.prod(S)
        condition_number = S[0] / S[-1] if S[-1] > 1e-6 else np.inf
        is_singular = condition_number > 100  # Threshold for near-singularity

        return {
            "manipulability": float(manipulability),
            "condition_number": float(condition_number),
            "smallest_singular_value": float(S[-1]),
            "singular_values": S.tolist(),
            "is_singular": bool(is_singular),
            "U_matrix": U,  # Principal directions in task space
            "V_matrix": Vt.T,  # Principal directions in joint space
        }

    def get_easiest_task_direction(self, q_rad: ndarray) -> ndarray:
        """Get the direction in task space that requires least joint effort.

        This is the first column of the U matrix from SVD.

        Args:
            q_rad (ndarray): Joint angles in radians

        Returns:
            ndarray: 6D direction vector
        """
        J = self.get_jacobian(q_rad)
        U, S, _ = np.linalg.svd(J)
        return U[:, 0]

    def get_hardest_task_direction(self, q_rad: ndarray) -> ndarray:
        """Get the direction in task space that requires most joint effort.

        This is the last column of the U matrix from SVD.

        Args:
            q_rad (ndarray): Joint angles in radians

        Returns:
            ndarray: 6D direction vector
        """
        J = self.get_jacobian(q_rad)
        U, S, _ = np.linalg.svd(J)
        return U[:, -1]

    # ========== UTILITY METHODS ==========

    def set_current_state(self, q_rad: ndarray) -> None:
        """Update the internal state of current joint angles.

        Args:
            q_rad (ndarray): Current joint angles in radians
        """
        self.current_q_rad = np.asarray(q_rad, dtype=float)

    def get_current_state(self) -> ndarray:
        """Get the current joint angles in radians.

        Returns:
            ndarray: Current joint angles [q1, q2, q3, q4, q5, q6] in radians
        """
        return np.copy(self.current_q_rad)


# ========== EXAMPLE USAGE PATTERNS ==========

def example_straight_line_motion():
    """Example: Move end-effector in a straight line in base frame."""
    # Pseudocode - replace with actual robot initialization
    # robot = create_robot()
    # controller = CartesianVelocityController(robot, dt=0.02)
    # controller.set_current_state(np.radians([0, 0, 0, 0, -90, 0]))
    #
    # # Linear velocity in +X direction at 50 mm/s
    # controller.cartesian_vel_ctrl_simple(
    #     x_dot_func=lambda t: np.array([50, 0, 0, 0, 0, 0]),
    #     duration=5.0,
    #     frame="base"
    # )
    pass


def example_circular_motion():
    """Example: End-effector traces a circle in XY plane."""
    # def circle_xy(t, radius=100, period=20):
    #     """Return desired velocity for circular motion."""
    #     angle = 2 * np.pi * t / period
    #     # Velocity is perpendicular to radius: move tangentially
    #     radius_vel = 2 * np.pi * radius / period
    #     vx = -radius_vel * np.sin(angle)
    #     vy = radius_vel * np.cos(angle)
    #     return np.array([vx, vy, 0, 0, 0, 0])
    #
    # controller.cartesian_vel_ctrl_adaptive(
    #     x_dot_func=circle_xy,
    #     duration=20.0,
    #     frame="base"
    # )
    pass


def example_dynamic_damping():
    """Example: Use dynamic damping for safety near singularities."""
    # controller.cartesian_vel_ctrl_damped(
    #     x_dot_func=lambda t: np.array([30 * np.sin(t), 0, 0, 0, 0, 0]),
    #     duration=10.0,
    #     frame="base",
    #     lambda_sq=0.01  # Adjust based on desired stability
    # )
    pass


if __name__ == "__main__":
    print(__doc__)
    print("\nTemplate loaded successfully.")
    print("Use CartesianVelocityController class for Cartesian space velocity control.")
