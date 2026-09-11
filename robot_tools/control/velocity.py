"""Velocity Controller Module

This module provides velocity control functionality for the small robot arm,
including joint-space and Cartesian-space velocity control with smoothing.

Classes:
    VelocityController: Velocity controller for the robot arm
"""

import time
import logging
import os
from typing import Callable, Dict, List
import numpy as np
from numpy import ndarray
from robot_tools.analysis import jacobian_manipulability
from robot_tools.models.arctos.profile import ARCTOS_6DOF_SPEC
# from robot_tools.trajectory.path_optimizer import PathOptimizer
from .base import BaseController, HardwareInterface

logger = logging.getLogger(__name__)

manipulability = jacobian_manipulability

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

    def _position_base_from_current(self, q_rad: ndarray) -> ndarray:
        """Return end-effector position (mm) in base frame for current joint angles."""
        if hasattr(self.robot, "fk"):
            t_now = self.robot.fk(q_rad)
            return np.asarray(t_now[:3, 3], dtype=float)
        if hasattr(self.robot, "fkine"):
            t_now = self.robot.fkine(q_rad)
            t_arr = t_now.A if hasattr(t_now, "A") else np.asarray(t_now, dtype=float)
            return np.asarray(t_arr[:3, 3], dtype=float)
        raise AttributeError("Robot model must implement fk() or fkine() for Cartesian feedback.")

    @staticmethod
    def _wrapped_angle_delta(q_now: ndarray, q_prev: ndarray) -> ndarray:
        """Return per-joint shortest signed angular delta in radians."""
        dq = np.asarray(q_now, dtype=float) - np.asarray(q_prev, dtype=float)
        return np.arctan2(np.sin(dq), np.cos(dq))

    def _twist_to_base(self, x_dot: ndarray, q_rad: ndarray, frame: str) -> ndarray:
        """Map 6D Cartesian twist from requested frame to base frame."""
        frame_lc = self._canonical_twist_frame(frame)
        x_dot = np.asarray(x_dot, dtype=float).reshape(6)
        if frame_lc == "base":
            return x_dot
        if frame_lc == "tool":
            r_0e = self._rotation_base_from_current(q_rad)
            v = r_0e @ x_dot[:3]
            w = r_0e @ x_dot[3:]
            return np.hstack((v, w))
        raise ValueError(f"Unsupported frame '{frame}'. Expected a space/base or body/tool frame.")

    @staticmethod
    def _canonical_twist_frame(frame: str) -> str:
        """Normalize twist-frame aliases to the internal base/tool naming."""
        frame_lc = str(frame).strip().lower()
        if frame_lc in {"base", "space", "spatial", "world"}:
            return "base"
        if frame_lc in {"tool", "body", "tcp", "end_effector", "end-effector", "ee"}:
            return "tool"
        raise ValueError(f"Unsupported frame '{frame}'.")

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

    def _send_joint_target_with_velocity(self, q_rad: ndarray, q_dot_rad_s: ndarray, ack: bool) -> None:
        """Send joint position target with per-axis velocity for better timing fidelity."""
        if hasattr(self.conn, "send2Arduino"):
            q_deg = tuple(np.degrees(np.asarray(q_rad, dtype=float)))
            qd_deg_s = np.abs(np.degrees(np.asarray(q_dot_rad_s, dtype=float)))
            # Keep a non-zero floor so low-speed axes overcome deadband/stiction.
            min_vel_deg_s = float(getattr(self, "min_stream_joint_vel_deg_s", 3.0))
            qd_deg_s = tuple(np.maximum(qd_deg_s, min_vel_deg_s))
            cmd = {
                "header": "g",
                "joint_angle": q_deg,
                "joint_velocity_deg_s": qd_deg_s,
                "ack": bool(ack),
                "stream": True,
            }
            if self.conn.send2Arduino(cmd):
                self.current_angles = tuple(float(v) for v in np.asarray(q_rad, dtype=float))
                return
        self.move_to_angles(q_rad, header='g', ack=ack)

    def _read_encoder_feedback(
        self,
        q_rad: ndarray,
        use_encoder_feedback: bool,
        fb_last_q: ndarray | None,
    ) -> tuple[ndarray, bool, bool, ndarray | None]:
        """Optionally return validated encoder feedback."""
        if not use_encoder_feedback or not hasattr(self.conn, "get_joint_angles_deg"):
            return q_rad, False, False, fb_last_q

        q_current = np.asarray(q_rad, dtype=float)
        try:
            max_age_ms = 250
            q_deg_fb = self.conn.get_joint_angles_deg(refresh=False, max_age_ms=max_age_ms)
            if q_deg_fb is None:
                q_deg_fb = self.conn.get_joint_angles_deg(refresh=True, timeout_ms=60, max_age_ms=max_age_ms)
            if q_deg_fb is None:
                return q_rad, False, False, fb_last_q

            q_new = np.radians(np.asarray(q_deg_fb, dtype=float))
            if q_new.shape != q_current.shape or not np.all(np.isfinite(q_new)):
                return q_rad, False, False, fb_last_q

            # Reject improbable joints outside configured limits (with a small guard).
            profile_limits = np.array(ARCTOS_6DOF_SPEC.joint_limits_deg, dtype=float)
            min_lim = np.radians(profile_limits[:, 0]) - np.deg2rad(3.0)
            max_lim = np.radians(profile_limits[:, 1]) + np.deg2rad(3.0)
            if np.any(q_new < min_lim) or np.any(q_new > max_lim):
                return q_rad, False, False, fb_last_q

            # Reject large encoder jumps that are unlikely to be valid for one control interval.
            if fb_last_q is not None:
                delta_prev = np.abs(self._wrapped_angle_delta(q_new, np.asarray(fb_last_q, dtype=float)))
                max_qdot = float(np.max(np.abs(self.max_q_dot_rad)))
                delta_prev_tol = max(max_qdot * self.dt * 6.0 + np.deg2rad(12.0), np.deg2rad(12.0))
                if np.any(delta_prev > delta_prev_tol):
                    return q_rad, False, False, fb_last_q

            # Optional compatibility check against current commanded state.
            delta_cmd = np.abs(self._wrapped_angle_delta(q_new, q_current))
            max_qdot = float(np.max(np.abs(self.max_q_dot_rad)))
            delta_cmd_tol = max(max_qdot * self.dt * 2.5 + np.deg2rad(8.0), np.deg2rad(8.0))
            if np.any(delta_cmd > delta_cmd_tol):
                return q_rad, False, False, fb_last_q

            fb_changed = fb_last_q is None or np.linalg.norm(q_new - fb_last_q) > 1e-7
            return q_new, True, fb_changed, q_new.copy()
        except Exception:
            return q_rad, False, False, fb_last_q

    def _effective_task_command(
        self,
        J: ndarray,
        x_dot: ndarray,
        q_rad: ndarray,
        strict_circle_mode: bool,
        p_ref: ndarray | None,
        pos_feedback_gain: float,
        strict_max_cart_speed_mm_s: float,
        strict_max_pos_err_mm: float,
    ) -> tuple[ndarray, ndarray, ndarray, float, float, ndarray | None]:
        """Build task command, then apply singularity policy."""
        if strict_circle_mode:
            J_eff, x_eff, p_err, p_ref = self._build_strict_circle_task_command(
                J=J,
                x_dot=x_dot,
                q_rad=q_rad,
                p_ref=p_ref,
                pos_feedback_gain=pos_feedback_gain,
                strict_max_cart_speed_mm_s=strict_max_cart_speed_mm_s,
                strict_max_pos_err_mm=strict_max_pos_err_mm,
            )
        else:
            J_eff, x_eff, p_err = self._build_standard_task_command(J=J, x_dot=x_dot)
        x_eff, w, lambda_sq = self._apply_singularity_avoidance(
            J_eff=J_eff,
            x_eff=x_eff,
            strict_circle_mode=strict_circle_mode,
        )
        return J_eff, x_eff, p_err, w, lambda_sq, p_ref

    def _build_standard_task_command(
        self,
        J: ndarray,
        x_dot: ndarray,
    ) -> tuple[ndarray, ndarray, ndarray]:
        """Build the default full-task command with no special path policy."""
        J_eff = J
        x_eff = np.asarray(x_dot, dtype=float)
        p_err = np.zeros(3, dtype=float)
        return J_eff, x_eff, p_err

    def _build_strict_circle_task_command(
        self,
        J: ndarray,
        x_dot: ndarray,
        q_rad: ndarray,
        p_ref: ndarray | None,
        pos_feedback_gain: float,
        strict_max_cart_speed_mm_s: float,
        strict_max_pos_err_mm: float,
    ) -> tuple[ndarray, ndarray, ndarray, ndarray]:
        """Build translation-only task command for path-fidelity circle control."""
        J_eff = J[:3, :]
        x_ff = np.asarray(x_dot[:3], dtype=float)
        p_cur = self._position_base_from_current(q_rad)
        if p_ref is None:
            p_ref = p_cur.copy()
        p_ref = p_ref + x_ff * self.dt
        p_err = p_ref - p_cur
        p_err_norm = float(np.linalg.norm(p_err))
        if p_err_norm > float(strict_max_pos_err_mm) > 1e-9:
            p_err = p_err * (float(strict_max_pos_err_mm) / p_err_norm)
        x_fb = np.clip(float(pos_feedback_gain) * p_err, -30.0, 30.0)
        x_eff = x_ff + x_fb
        x_eff_norm = float(np.linalg.norm(x_eff))
        if x_eff_norm > float(strict_max_cart_speed_mm_s) > 1e-9:
            x_eff = x_eff * (float(strict_max_cart_speed_mm_s) / x_eff_norm)
        return J_eff, x_eff, p_err, p_ref

    def _apply_singularity_avoidance(
        self,
        J_eff: ndarray,
        x_eff: ndarray,
        *,
        strict_circle_mode: bool,
    ) -> tuple[ndarray, float, float]:
        """Scale task command and damping based on Jacobian conditioning."""
        s_eff = np.linalg.svd(J_eff, compute_uv=False)
        w = float(np.prod(s_eff))
        s_min = float(np.min(s_eff)) if s_eff.size else 0.0
        x_eff_safe = np.asarray(x_eff, dtype=float)
        if s_min < float(self.manipulability_threshold):
            speed_scale = max(s_min / float(self.manipulability_threshold), 0.15)
            x_eff_safe = x_eff_safe * speed_scale

        if strict_circle_mode:
            lambda_sq = 1e-4
        else:
            w_max = 0.01
            lambda_max = 0.1
            lambda_sq = (lambda_max**2) * (1 - np.clip(w / w_max, 0, 1))**2
            lambda_sq = max(lambda_sq, 1e-4)

        return x_eff_safe, w, lambda_sq

    @staticmethod
    def _dls_inverse(J_eff: ndarray, lambda_sq: float) -> ndarray:
        """Compute damped least-squares inverse for an effective task Jacobian."""
        JT = J_eff.T
        JJT = J_eff @ JT
        JJT_damped = JJT + lambda_sq * np.eye(J_eff.shape[0])
        try:
            return JT @ np.linalg.pinv(JJT_damped)
        except np.linalg.LinAlgError:
            return JT @ np.linalg.pinv(JJT + 0.01 * np.eye(J_eff.shape[0]))

    def _measured_velocity_metrics(
        self,
        strict_circle_mode: bool,
        fb_used: bool,
        fb_prev_q: ndarray | None,
        q_fb: ndarray | None,
        J_eff: ndarray,
        x_eff: ndarray,
    ) -> tuple[ndarray, float, bool]:
        """Estimate measured Cartesian velocity from feedback joint deltas."""
        v_meas_step = np.zeros(3, dtype=float)
        v_err_norm_step = 0.0
        if not strict_circle_mode or not fb_used or q_fb is None or fb_prev_q is None:
            return v_meas_step, v_err_norm_step, False
        dq_fb = self._wrapped_angle_delta(q_fb, fb_prev_q)
        qdot_fb = dq_fb / self.dt
        qdot_fb_limit = 3.0 * np.max(np.atleast_1d(self.max_q_dot_rad))
        if np.any(np.abs(qdot_fb) > qdot_fb_limit):
            return v_meas_step, v_err_norm_step, True
        v_meas_step = J_eff @ qdot_fb
        v_err_norm_step = float(np.linalg.norm(x_eff - v_meas_step))
        return v_meas_step, v_err_norm_step, False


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

                self._send_joint_target_with_velocity(q_rad, q_dot, ack=True)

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
        strict_circle_mode: bool = False,
        use_encoder_feedback: bool = False,
        command_ack: bool = True,
        pos_feedback_gain: float = 0.8,
        strict_max_cart_speed_mm_s: float = 12.0,
        strict_max_pos_err_mm: float = 20.0,
        collect_metrics: bool = False,
        step_callback: Callable[[dict], None] | None = None,
    ):
        """Velocity control with proper error handling and smoothing.

        Args:
            x_dot_func (callable): Function returning 6D velocity vector in (mm/s, rad/s)
            duration (float): Duration to run control
            frame (str): Twist frame, either space/base/world or body/tool/tcp
            strict_circle_mode (bool): If True, prioritize Cartesian path fidelity for
                planar circles (translation-only Jacobian solve, fixed small damping,
                no EMA smoothing). Keeps only hard joint-velocity scaling for safety.
            use_encoder_feedback (bool): If True and hardware supports it, read encoder
                joint angles each cycle for diagnostics/state feedback only.
            command_ack (bool): Passed to move_to_angles(..., ack=...). For high-rate
                velocity loops, False usually gives smoother streaming on CAN.
            pos_feedback_gain (float): Proportional gain [1/s] for Cartesian position
                outer-loop correction in strict mode.
            strict_max_cart_speed_mm_s (float): Max norm of translation command in
                strict mode after feedforward+feedback fusion.
            strict_max_pos_err_mm (float): Clamp for Cartesian position error used by
                strict-mode outer-loop feedback (anti-windup).
            collect_metrics (bool): If True, return run metrics for tuning/evaluation.
        """

        n_steps = int(duration / self.dt)
        self._q_dot_prev = np.zeros_like(self._q_dot_prev)
        start_time = time.perf_counter()
        fb_hits = 0
        fb_misses = 0
        fb_last_q = None
        fb_prev_q = None
        p_ref = None
        p_cmd_ref: ndarray | None = None
        fb_spike_rejects = 0
        perr_hist: list[float] = []
        verr_hist: list[float] = []
        vff_hist: list[float] = []
        vmeas_hist: list[float] = []
        diag_print = os.getenv("ARCTOS_VELCTRL_DIAG", "0").strip() in ("1", "true", "TRUE", "yes", "YES")

        for i in range(n_steps):
            t = i * self.dt
            try:
                # close loop
                q_cmd = np.array(self.current_angles, dtype=float)
                q_fb, fb_used, fb_changed, fb_last_q = self._read_encoder_feedback(
                    q_rad=q_cmd,
                    use_encoder_feedback=use_encoder_feedback,
                    fb_last_q=fb_last_q,
                )
                if use_encoder_feedback:
                    if fb_used:
                        fb_hits += 1
                    else:
                        fb_misses += 1
                J = self.robot.jacob0(q_cmd)
                min_eig, max_eig, w, vec = manipulability(J)
                # Compute task twist in base frame.
                x_dot = self._twist_to_base(x_dot_func(t), q_cmd, frame)

                J_eff, x_eff, p_err, w, lambda_sq, p_ref = self._effective_task_command(
                    J=J,
                    x_dot=x_dot,
                    q_rad=q_cmd,
                    strict_circle_mode=strict_circle_mode,
                    p_ref=p_ref,
                    pos_feedback_gain=pos_feedback_gain,
                    strict_max_cart_speed_mm_s=strict_max_cart_speed_mm_s,
                    strict_max_pos_err_mm=strict_max_pos_err_mm,
                )
                J_dls = self._dls_inverse(J_eff=J_eff, lambda_sq=lambda_sq)

                # Compute joint velocities from effective task command.
                q_dot_raw = J_dls @ x_eff
                if strict_circle_mode:
                    max_ratios = np.abs(q_dot_raw / np.atleast_1d(self.max_q_dot_rad))
                    scaling = 1.0 / np.max(max_ratios) if np.any(max_ratios > 1.0) else 1.0
                    self._last_saturation_ratio = float(np.max(max_ratios))
                    q_dot = q_dot_raw * scaling
                    self._q_dot_prev = q_dot
                else:
                    q_dot = self._smooth_q_dot(q_dot_raw)
                q_cmd += q_dot * self.dt    # integral (q_dot to q)
                self._send_joint_target_with_velocity(q_cmd, q_dot, ack=command_ack)
                if p_cmd_ref is None:
                    try:
                        p_cmd_ref = self._position_base_from_current(q_cmd)
                    except Exception:
                        p_cmd_ref = np.zeros(3, dtype=float)
                else:
                    p_cmd_ref = p_cmd_ref + x_eff[:3] * self.dt

                v_meas_step, v_err_norm_step, spike_rejected = self._measured_velocity_metrics(
                    strict_circle_mode=strict_circle_mode,
                    fb_used=fb_used,
                    fb_prev_q=fb_prev_q,
                    q_fb=q_fb if fb_used else None,
                    J_eff=J_eff,
                    x_eff=x_eff,
                )
                if spike_rejected:
                    fb_spike_rejects += 1
                if strict_circle_mode:
                    perr_hist.append(float(np.linalg.norm(p_err)))
                    verr_hist.append(v_err_norm_step)
                    vff_hist.append(float(np.linalg.norm(x_eff)))
                    vmeas_hist.append(float(np.linalg.norm(v_meas_step)))

                # Debug prints
                if i % max(1, int(1.0 / self.dt)) == 0:
                    logger.debug(
                        "cartesian ctrl t=%.2fs w=%.6f lambda_sq=%.6f j_dls_norm=%.6f s_min=%.6f sat=%.2f fb=%s fbchg=%s fbhit=%d fbmiss=%d",
                        t,
                        w,
                        lambda_sq,
                        np.linalg.norm(J_dls),
                        float(np.min(np.linalg.svd(J, compute_uv=False))),
                        self._last_saturation_ratio,
                        str(fb_used),
                        str(fb_changed),
                        fb_hits,
                        fb_misses,
                    )
                    if diag_print:
                        vcmd_norm = float(np.linalg.norm(x_eff))
                        vmeas_norm = float(np.linalg.norm(v_meas_step))
                        track_ratio = (vmeas_norm / vcmd_norm) if vcmd_norm > 1e-9 else 0.0
                        print(
                            f"[veldiag] t={t:.2f}s sat={self._last_saturation_ratio:.2f} "
                            f"fb={fb_used} fbchg={fb_changed} fbhit={fb_hits} fbmiss={fb_misses} "
                            f"perr={float(np.linalg.norm(p_err)):.2f}mm "
                            f"vcmd={vcmd_norm:.2f} vmeas={vmeas_norm:.2f} "
                            f"track_ratio={track_ratio:.2f} verr={v_err_norm_step:.2f} "
                            f"spike_rej={fb_spike_rejects}"
                        )
                if strict_circle_mode and fb_used and q_fb is not None:
                    fb_prev_q = np.array(q_fb, dtype=float)

                # Optional step callback for diagnostics/recording.
                if step_callback is not None:
                    try:
                        p_meas = self._position_base_from_current(q_cmd)
                    except Exception:
                        p_meas = np.zeros(3, dtype=float)
                    p_meas_fb: list[float] | None = None
                    if fb_used and q_fb is not None:
                        try:
                            p_meas_fb = self._position_base_from_current(q_fb).tolist()
                        except Exception:
                            p_meas_fb = None
                    step_payload = {
                        "step": i,
                        "t": float(t),
                        "q_rad": q_cmd.tolist(),
                        "x_dot": x_dot.tolist(),
                        "x_eff": x_eff.tolist(),
                        "p_cmd": p_cmd_ref.tolist(),
                        "p_meas": np.asarray(p_meas, dtype=float).tolist(),
                        "p_err_norm": float(np.linalg.norm(p_err)),
                        "vcmd_norm": float(np.linalg.norm(x_eff)),
                        "vmeas_norm": float(np.linalg.norm(v_meas_step)),
                        "sat": float(self._last_saturation_ratio),
                        "verr": float(v_err_norm_step),
                        "fb_used": bool(fb_used),
                        "fb_changed": bool(fb_changed),
                        "fb_hits": int(fb_hits),
                        "fb_misses": int(fb_misses),
                        "p_meas_fb": p_meas_fb,
                    }
                    step_callback(step_payload)

                # Fixed time synchronization
                next_time = start_time + (i + 1) * self.dt
                time.sleep(max(0, next_time - time.perf_counter()))
            except Exception as e:
                print(f"Error in cartesian space velocity control at step {i}: {e}")
                break

        if not collect_metrics:
            return None
        if not perr_hist:
            return {
                "ok": False,
                "samples": 0,
                "fb_hits": fb_hits,
                "fb_misses": fb_misses,
                "mean_perr_mm": float("inf"),
                "max_perr_mm": float("inf"),
                "mean_verr": float("inf"),
                "mean_vff": 0.0,
                "mean_vmeas": 0.0,
            }
        return {
            "ok": True,
            "samples": len(perr_hist),
            "fb_hits": fb_hits,
            "fb_misses": fb_misses,
            "fb_spike_rejects": fb_spike_rejects,
            "mean_perr_mm": float(np.mean(perr_hist)),
            "max_perr_mm": float(np.max(perr_hist)),
            "mean_verr": float(np.mean(verr_hist)),
            "mean_vff": float(np.mean(vff_hist)),
            "mean_vmeas": float(np.mean(vmeas_hist)),
        }

    def space_twist_ctrl(
        self,
        V_s_func: Callable[[float], ndarray],
        duration: float,
        **kwargs,
    ):
        """Control the robot with a twist expressed in the space/base frame."""
        return self.cartesian_space_vel_ctrl(
            x_dot_func=V_s_func,
            duration=duration,
            frame="space",
            **kwargs,
        )

    def body_twist_ctrl(
        self,
        V_b_func: Callable[[float], ndarray],
        duration: float,
        **kwargs,
    ):
        """Control the robot with a twist expressed in the body/tool frame."""
        return self.cartesian_space_vel_ctrl(
            x_dot_func=V_b_func,
            duration=duration,
            frame="body",
            **kwargs,
        )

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
