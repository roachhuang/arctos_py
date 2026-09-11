"""Arctos CAN hardware adapter for controller-level motor commands.

This bridges legacy controller calls (send2Arduino/serial-like commands)
to the MKS CAN driver.
"""

from __future__ import annotations

import math
import os
import time
import logging
from dataclasses import dataclass
# from typing import Sequence

import numpy as np

from .mks_servo_driver import MksServoDriver, CANCommands
from .profile import ARCTOS_6DOF_SPEC

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _AxisRuntime:
    can_id: int
    gear_ratio: float
    min_deg: float
    max_deg: float
    deg_to_counts: float
    counts_to_deg: float
    command_rpm: int
    min_rpm: int
    max_rpm: int
    accel_cmd: int
    joint_to_motor_sign: float


class _SerialCompat:
    """Minimal compatibility shim for legacy `conn.ser.write(...)` calls."""

    def __init__(self, hw: "ArctosCanHardwareInterface"):
        self._hw = hw

    def write(self, data: bytes) -> None:
        try:
            cmd = data.decode("utf-8").strip()
        except Exception:
            return
        if cmd == "en":
            self._hw.enable()
        elif cmd == "dis":
            self._hw.disable()
        elif cmd == "g28":
            self._hw.calibrate()
        elif cmd == "eOn":
            self._hw.grab()
        elif cmd == "eOff":
            self._hw.drop()


class ArctosCanHardwareInterface:
    """Controller-side CAN hardware transport for Arctos."""

    ENCODER_COUNTS_PER_REV = 16384
    WRIST_COUNT_EPS = 5
    CAN6_STARTUP_ID = 6
    CAN6_DEFAULT_MODE = 5  # SR_vFOC
    CAN6_DEFAULT_CURRENT_MA = 1600
    CAN_STARTUP_CMD_GAP_S = 0.02
    # MKS F5 (absolute-position) ack meanings from manual:
    # 0x00=run fail, 0x01=run starting, 0x02=run complete, 0x03=end-limit stopped.
    F5_STATUS_RUN_FAIL = 0x00
    F5_STATUS_RUN_START = 0x01
    F5_STATUS_RUN_COMPLETE = 0x02
    F5_STATUS_END_LIMIT_STOP = 0x03
    # C++ parity defaults (see arctos_hardware_interface.cpp clampRpm(..., 50, 2000)).
    DEFAULT_MIN_RPM = 50
    DEFAULT_MAX_RPM = 2000
    # Per-axis defaults from arctos.ros2_control.xacro (vel rad/s, acc device units).
    _AXIS_MAX_VEL_RAD_S = (1.0, 1.0, 1.0, 2.0, 2.0, 2.0)
    _AXIS_ACCEL_CMD = (1, 3, 3, 8, 8, 8)
    ENABLE_RETRY_COUNT = 3
    ENABLE_TIMEOUT_MS = 250
    ENABLE_RETRY_DELAY_S = 0.05

    def __init__(
        self,
        can_interface: str | None = None,
        rpm_default: int = 300,
        accel_default: int = 10,
        joint_velocity_default_deg_s: float | None = None,
    ):
        self.can_interface = can_interface or os.getenv("ARCTOS_CAN_INTERFACE", "can0")
        self.rpm_default = int(os.getenv("ARCTOS_DEFAULT_RPM", str(rpm_default)))
        self.accel_default = int(os.getenv("ARCTOS_DEFAULT_ACCEL", str(accel_default)))
        joint_vel_deg_s = (
            ARCTOS_6DOF_SPEC.default_joint_velocity_deg_s
            if joint_velocity_default_deg_s is None
            else float(joint_velocity_default_deg_s)
        )
        self.joint_velocity_default_deg_s = float(
            os.getenv("ARCTOS_DEFAULT_JOINT_VEL_DEG_S", str(joint_vel_deg_s))
        )

        self._driver = MksServoDriver(can_ids=[axis.can_id for axis in ARCTOS_6DOF_SPEC.axes])
        self._connected = False
        self._wrist_zero_set = False
        self._m5_zero_counts = 0
        self._m6_zero_counts = 0
        self._wrist_k = float(ARCTOS_6DOF_SPEC.wrist_mix_k)
        self._wrist_m6_sign = float(ARCTOS_6DOF_SPEC.wrist_motor6_sign)
        dof = ARCTOS_6DOF_SPEC.dof
        self._last_sent_deg = [float("nan")] * dof
        self._last_sent_counts = [-(2**31)] * dof
        self._last_sent_rpm = [-1] * dof
        self._gripper_raw = 0
        self.ser = _SerialCompat(self)

        limits = ARCTOS_6DOF_SPEC.joint_limits_deg
        axes = ARCTOS_6DOF_SPEC.axes
        self._axes: tuple[_AxisRuntime, ...] = tuple(
            _AxisRuntime(
                can_id=axes[i].can_id,
                gear_ratio=axes[i].gear_ratio_motor_to_joint,
                min_deg=limits[i][0],
                max_deg=limits[i][1],
                deg_to_counts=(
                    float(axes[i].joint_to_motor_sign)
                    * abs(axes[i].gear_ratio_motor_to_joint)
                    * self.ENCODER_COUNTS_PER_REV
                    / 360.0
                ),
                counts_to_deg=(
                    1.0
                    / (
                        float(axes[i].joint_to_motor_sign)
                        * abs(axes[i].gear_ratio_motor_to_joint)
                        * self.ENCODER_COUNTS_PER_REV
                        / 360.0
                    )
                ),
                command_rpm=self._axis_rpm_for_joint_speed(
                    joint_speed_deg_s=self.joint_velocity_default_deg_s,
                    gear_ratio=axes[i].gear_ratio_motor_to_joint,
                    rpm_fallback=self.rpm_default,
                    min_rpm=self.DEFAULT_MIN_RPM,
                    max_rpm=self._axis_max_rpm_from_vel(
                        gear_ratio=axes[i].gear_ratio_motor_to_joint,
                        max_vel_rad_s=self._AXIS_MAX_VEL_RAD_S[i],
                        rpm_default_max=self.DEFAULT_MAX_RPM,
                    ),
                ),
                min_rpm=self.DEFAULT_MIN_RPM,
                max_rpm=self._axis_max_rpm_from_vel(
                    gear_ratio=axes[i].gear_ratio_motor_to_joint,
                    max_vel_rad_s=self._AXIS_MAX_VEL_RAD_S[i],
                    rpm_default_max=self.DEFAULT_MAX_RPM,
                ),
                accel_cmd=int(self._AXIS_ACCEL_CMD[i]),
                joint_to_motor_sign=float(axes[i].joint_to_motor_sign),
            )
            for i in range(dof)
        )

    def connect(self) -> bool:
        self._connected = self._driver.connect(self.can_interface)
        if self._connected:
            if not self._configure_can_id6_startup():
                logger.warning(
                    "CAN-ID6 startup configuration incomplete; continuing with existing drive settings. "
                    "Set ARCTOS_MKS_CFG_CANID6_STRICT=1 to restore fail-fast behavior."
                )
            self._initialize_wrist_zero()
        return self._connected

    def disconnect(self) -> None:
        self._driver.deactive()
        self._connected = False

    def enable(self) -> None:
        for axis in self._axes:
            status = self._driver.STATUS_PENDING
            for attempt in range(self.ENABLE_RETRY_COUNT):
                status = self._driver.enableMotorSync(
                    axis.can_id,
                    True,
                    timeout_ms=self.ENABLE_TIMEOUT_MS,
                )
                if status == 0x01:
                    break
                logger.warning(
                    "Enable motor retry %d/%d failed for CAN ID %d (status=0x%02X)",
                    attempt + 1,
                    self.ENABLE_RETRY_COUNT,
                    axis.can_id,
                    int(status) & 0xFF,
                )
                time.sleep(self.ENABLE_RETRY_DELAY_S)
        self._initialize_wrist_zero()

    def disable(self) -> None:
        for axis in self._axes:
            self._driver.enableMotorSync(axis.can_id, False, timeout_ms=200)

    def calibrate(self) -> None:
        for axis in self._axes:
            self._driver.homeSync(axis.can_id, timeout_ms=5000)

    def grab(self) -> None:
        # No gripper CAN frame path in this repo yet; keep state for future extension.
        self._gripper_raw = 255

    def drop(self) -> None:
        self._gripper_raw = 0

    def send2Arduino(self, cmd: dict) -> bool:
        """Legacy command entrypoint used by controller code.

        Expects `cmd["joint_angle"]` in degrees for all configured joints.
        """
        if not self._connected:
            logger.warning("Ignoring joint command while disconnected")
            return False
        joint_deg = np.array(list(cmd["joint_angle"]), dtype=float)
        if joint_deg.shape[0] != ARCTOS_6DOF_SPEC.dof or np.any(~np.isfinite(joint_deg)):
            logger.warning("Invalid joint command payload: %s", cmd)
            return False
        ack = bool(cmd.get("ack", True))
        stream = bool(cmd.get("stream", False))
        joint_vel_deg_s = None
        if "joint_velocity_deg_s" in cmd:
            try:
                vel_arr = np.array(list(cmd["joint_velocity_deg_s"]), dtype=float)
                if vel_arr.shape[0] == ARCTOS_6DOF_SPEC.dof and np.all(np.isfinite(vel_arr)):
                    joint_vel_deg_s = vel_arr
                else:
                    logger.warning("Ignoring invalid joint_velocity_deg_s payload: %s", cmd.get("joint_velocity_deg_s"))
            except Exception:
                logger.warning("Ignoring malformed joint_velocity_deg_s payload")

        # J1..J4 direct mapping.
        for i in range(4):
            axis = self._axes[i]
            target_deg = float(np.clip(joint_deg[i], axis.min_deg, axis.max_deg))
            rpm = axis.command_rpm
            if joint_vel_deg_s is not None:
                rpm = self._axis_rpm_for_joint_speed(
                    joint_speed_deg_s=float(joint_vel_deg_s[i]),
                    gear_ratio=axis.gear_ratio,
                    rpm_fallback=axis.command_rpm,
                    min_rpm=axis.min_rpm,
                    max_rpm=axis.max_rpm,
                )
            if (not stream) and self._skip_joint_send(i, target_deg, axis, rpm):
                continue
            counts = self._degrees_to_counts(target_deg, axis)
            if not self._run_position(axis.can_id, counts, rpm, axis.accel_cmd, ack=ack):
                return False
            self._last_sent_deg[i] = target_deg
            self._last_sent_rpm[i] = int(rpm)

        # Wrist coupling for J5/J6 (B/C joints -> motor 5/6).
        if not self._wrist_zero_set:
            self._initialize_wrist_zero()
        if not self._wrist_zero_set:
            logger.warning("Wrist zero not initialized; skipping J5/J6 command")
            return False

        b_axis = self._axes[4]
        c_axis = self._axes[5]
        b_deg = float(np.clip(joint_deg[4], b_axis.min_deg, b_axis.max_deg))
        c_deg = float(np.clip(self._normalize_degrees(joint_deg[5]), c_axis.min_deg, c_axis.max_deg))

        m5_rel_deg = self._wrist_k * (b_deg + c_deg)
        m6_rel_deg = self._wrist_k * (b_deg - c_deg)

        c5 = self._m5_zero_counts + self._degrees_to_counts(m5_rel_deg, b_axis)
        c6 = self._m6_zero_counts + self._degrees_to_counts(
            m6_rel_deg * self._wrist_m6_sign, c_axis
        )
        rpm5 = b_axis.command_rpm
        rpm6 = c_axis.command_rpm
        if joint_vel_deg_s is not None:
            b_vel = float(joint_vel_deg_s[4])
            c_vel = float(joint_vel_deg_s[5])
            m5_vel = abs(self._wrist_k * (b_vel + c_vel))
            m6_vel = abs(self._wrist_k * (b_vel - c_vel))
            if m5_vel > 1e-6:
                rpm5 = self._axis_rpm_for_joint_speed(
                    joint_speed_deg_s=m5_vel,
                    gear_ratio=b_axis.gear_ratio,
                    rpm_fallback=b_axis.command_rpm,
                    min_rpm=b_axis.min_rpm,
                    max_rpm=b_axis.max_rpm,
                )
            if m6_vel > 1e-6:
                rpm6 = self._axis_rpm_for_joint_speed(
                    joint_speed_deg_s=m6_vel,
                    gear_ratio=c_axis.gear_ratio,
                    rpm_fallback=c_axis.command_rpm,
                    min_rpm=c_axis.min_rpm,
                    max_rpm=c_axis.max_rpm,
                )

        wrist_counts_changed = (
            abs(c5 - self._last_sent_counts[4]) > self.WRIST_COUNT_EPS
            or abs(c6 - self._last_sent_counts[5]) > self.WRIST_COUNT_EPS
        )
        wrist_rpm_changed = (
            abs(int(rpm5) - int(self._last_sent_rpm[4])) > 1
            or abs(int(rpm6) - int(self._last_sent_rpm[5])) > 1
        )
        if stream or wrist_counts_changed or wrist_rpm_changed:
            ok5 = self._run_position(b_axis.can_id, c5, rpm5, b_axis.accel_cmd, ack=ack)
            ok6 = self._run_position(c_axis.can_id, c6, rpm6, c_axis.accel_cmd, ack=ack)
            if not (ok5 and ok6):
                return False
            self._last_sent_counts[4] = c5
            self._last_sent_counts[5] = c6
            self._last_sent_deg[4] = b_deg
            self._last_sent_deg[5] = c_deg
            self._last_sent_rpm[4] = int(rpm5)
            self._last_sent_rpm[5] = int(rpm6)
        return True

    def _run_position(self, can_id: int, target_counts: int, rpm: int, accel_cmd: int, ack: bool) -> bool:
        if ack:
            status = self._driver.runPositionAbsSync(
                can_id,
                int(rpm),
                int(accel_cmd),
                int(target_counts),
                timeout_ms=100,
            )
            # For F5 motion command, both "run starting" and "run complete" are valid success states.
            if status in (self.F5_STATUS_RUN_START, self.F5_STATUS_RUN_COMPLETE):
                return True

            if status == self.F5_STATUS_END_LIMIT_STOP:
                logger.error(
                    "runPositionAbsSync stopped at end limit: can_id=%d target=%d rpm=%d acc=%d status=0x%02X",
                    can_id,
                    int(target_counts),
                    int(rpm),
                    int(accel_cmd),
                    int(status) & 0xFF,
                )
                return False

            if status == self.F5_STATUS_RUN_FAIL:
                logger.error(
                    "runPositionAbsSync run failed: can_id=%d target=%d rpm=%d acc=%d status=0x%02X",
                    can_id,
                    int(target_counts),
                    int(rpm),
                    int(accel_cmd),
                    int(status) & 0xFF,
                )
                return False

            if status == self._driver.STATUS_PENDING:
                logger.error(
                    "runPositionAbsSync timed out waiting status: can_id=%d target=%d rpm=%d acc=%d status=0x%02X",
                    can_id,
                    int(target_counts),
                    int(rpm),
                    int(accel_cmd),
                    int(status) & 0xFF,
                )
                return False

            # Any unknown status is treated as failure for safety.
            logger.error(
                "runPositionAbsSync failed: can_id=%d target=%d rpm=%d acc=%d status=0x%02X",
                can_id,
                int(target_counts),
                int(rpm),
                int(accel_cmd),
                int(status) & 0xFF,
            )
            return False
        else:
            ok = self._driver.runPositionAbs(
                can_id,
                int(rpm),
                int(accel_cmd),
                int(target_counts),
            )
            if not ok:
                logger.error(
                    "runPositionAbs failed: can_id=%d target=%d rpm=%d acc=%d",
                    can_id,
                    int(target_counts),
                    int(rpm),
                    int(accel_cmd),
                )
            return bool(ok)

    def get_joint_angles_deg(
        self,
        refresh: bool = True,
        timeout_ms: int = 40,
        max_age_ms: int = 150,
    ) -> np.ndarray | None:
        """Read current joint angles from motor encoder counts.

        Returns joint angles in degrees as [J1..J6], or None when feedback is stale.
        """
        if not self._connected:
            return None

        for axis in self._axes:
            if refresh:
                ok = self._driver.queryPositionSync(axis.can_id, timeout_ms=timeout_ms)
                if not ok:
                    return None
            elif not self._driver.isPositionFresh(axis.can_id, max_age_ms=max_age_ms):
                return None

        counts = [self._driver.getPosition(axis.can_id) for axis in self._axes]

        # J1..J4 direct decode from encoder counts.
        joint_deg = np.zeros(ARCTOS_6DOF_SPEC.dof, dtype=float)
        for i in range(4):
            axis = self._axes[i]
            joint_deg[i] = counts[i] * axis.counts_to_deg

        # J5/J6 use coupled wrist mapping; decode around captured wrist zero.
        if not self._wrist_zero_set:
            self._initialize_wrist_zero()
        if not self._wrist_zero_set:
            return None

        b_axis = self._axes[4]
        c_axis = self._axes[5]
        c5_rel = counts[4] - self._m5_zero_counts
        c6_rel = counts[5] - self._m6_zero_counts

        m5_rel_deg = c5_rel * b_axis.counts_to_deg
        m6_rel_deg_signed = c6_rel * c_axis.counts_to_deg
        m6_rel_deg = m6_rel_deg_signed / self._wrist_m6_sign

        denom = 2.0 * self._wrist_k
        if abs(denom) < 1e-9:
            return None
        b_deg = (m5_rel_deg + m6_rel_deg) / denom
        c_deg = (m5_rel_deg - m6_rel_deg) / denom

        joint_deg[4] = float(np.clip(b_deg, b_axis.min_deg, b_axis.max_deg))
        joint_deg[5] = float(np.clip(self._normalize_degrees(c_deg), c_axis.min_deg, c_axis.max_deg))
        return joint_deg

    def _initialize_wrist_zero(self) -> None:
        b_axis = self._axes[4]
        c_axis = self._axes[5]
        c5 = 0
        c6 = 0
        fresh_ok = False
        for _ in range(4):
            self._driver.queryPositionSync(b_axis.can_id, timeout_ms=100)
            self._driver.queryPositionSync(c_axis.can_id, timeout_ms=100)
            c5 = self._driver.getPosition(b_axis.can_id)
            c6 = self._driver.getPosition(c_axis.can_id)
            b_fresh = self._driver.isPositionFresh(b_axis.can_id, max_age_ms=150)
            c_fresh = self._driver.isPositionFresh(c_axis.can_id, max_age_ms=150)
            if b_fresh and c_fresh:
                fresh_ok = True
                break
            time.sleep(0.01)
        if not fresh_ok:
            self._wrist_zero_set = False
            logger.warning("Wrist zero not confirmed (fresh encoder data unavailable)")
            return
        self._m5_zero_counts = c5
        self._m6_zero_counts = c6
        self._wrist_zero_set = True
        self._last_sent_counts[4] = c5
        self._last_sent_counts[5] = c6
    
    def _configure_can_id6_startup(self) -> bool:
        """Mirror ROS2 C++ startup configuration sequence for CAN-ID 6."""
        enable_cfg = self._parse_bool_config(
            "ARCTOS_MKS_CFG_CANID6_ENABLE",
            fallback_key="mks_cfg_canid6_enable",
            default=True,
        )
        if not enable_cfg:
            return True

        mode = self._parse_int_config(
            "ARCTOS_MKS_CFG_CANID6_MODE",
            fallback_key="mks_cfg_canid6_mode",
            default=self.CAN6_DEFAULT_MODE,
            lo=0,
            hi=5,
        )
        current_ma = self._parse_int_config(
            "ARCTOS_MKS_CFG_CANID6_MA",
            fallback_key="mks_cfg_canid6_ma",
            default=self.CAN6_DEFAULT_CURRENT_MA,
            lo=0,
            hi=3000,
        )
        strict_cfg = self._parse_bool_config(
            "ARCTOS_MKS_CFG_CANID6_STRICT",
            fallback_key="mks_cfg_canid6_strict",
            default=False,
        )
        can_id = self.CAN6_STARTUP_ID
        startup_ok = True
        startup_ok &= self._send_can6_startup_command(
            can_id,
            CANCommands.SET_SUBDIVISIONS,
            [0x10],
            "Mstep",
            "changing subdivisions",
            strict_cfg,
        )
        startup_ok &= self._send_can6_startup_command(
            can_id,
            CANCommands.SET_WORKING_MODE,
            [mode],
            "Mode",
            "changing working mode",
            strict_cfg,
        )
        startup_ok &= self._send_can6_startup_command(
            can_id,
            CANCommands.SET_ENABLE_SETTINGS,
            [0x00],
            "EN pin active level (low)",
            "changing EN pin active level",
            strict_cfg,
        )
        startup_ok &= self._send_can6_startup_command(
            can_id,
            CANCommands.SET_CURRENT,
            [(current_ma >> 8) & 0xFF, current_ma & 0xFF],
            "Run current",
            "changing run current",
            strict_cfg,
        )
        # Keep parity with current C++ behavior: always disable shaft protection here.
        startup_ok &= self._send_can6_startup_command(
            can_id,
            CANCommands.SET_SHAFT_PROTECTION,
            [0x00],
            "Protection disable",
            "disabling shaft protection",
            strict_cfg,
        )
        return startup_ok

    def _send_can6_startup_command(
        self,
        can_id: int,
        cmd: int,
        params: list[int],
        label: str,
        action_desc: str,
        strict_cfg: bool,
    ) -> bool:
        if self._send_checked_can_command(can_id, cmd, params, label):
            time.sleep(self.CAN_STARTUP_CMD_GAP_S)
            return True
        if strict_cfg:
            return False
        logger.warning(
            "CAN-ID6 %s configuration failed; continuing startup without %s. "
            "Set ARCTOS_MKS_CFG_CANID6_STRICT=1 to restore fail-fast behavior.",
            label,
            action_desc,
        )
        return False

    def _send_checked_can_command(self, can_id: int, cmd: int, params: list[int], label: str, timeout_ms: int = 150) -> bool:
        status = self._driver.sendCmdWithStatusSync(can_id, cmd, params, timeout_ms=timeout_ms)
        if status != 0x01:
            logger.error("CAN ID %d %s failed (cmd=0x%02X status=0x%02X)", can_id, label, cmd, status)
            return False
        return True

    @staticmethod
    def _parse_bool_config(key: str, fallback_key: str, default: bool) -> bool:
        raw = os.getenv(key, os.getenv(fallback_key, str(default)))
        val = raw.strip().lower()
        if val in {"1", "true", "yes", "on"}:
            return True
        if val in {"0", "false", "no", "off"}:
            return False
        return default

    @staticmethod
    def _parse_int_config(key: str, fallback_key: str, default: int, lo: int, hi: int) -> int:
        raw = os.getenv(key, os.getenv(fallback_key, str(default)))
        try:
            parsed = int(raw)
        except Exception:
            parsed = default
        return max(lo, min(hi, parsed))

    def _skip_joint_send(self, idx: int, target_deg: float, axis: _AxisRuntime, rpm: int) -> bool:
        prev = self._last_sent_deg[idx]
        if not math.isfinite(prev):
            return False
        # Allow re-send when speed command changes materially; required for settle loops.
        prev_rpm = int(self._last_sent_rpm[idx])
        if prev_rpm < 0 or abs(int(rpm) - prev_rpm) > 1:
            return False
        threshold = 3.0 * self._min_step_joint_deg(axis)
        return abs(target_deg - prev) <= threshold

    @classmethod
    def _min_step_joint_deg(cls, axis: _AxisRuntime) -> float:
        return abs(axis.counts_to_deg)

    @classmethod
    def _degrees_to_counts(cls, degrees: float, axis: _AxisRuntime) -> int:
        return int(round(degrees * axis.deg_to_counts))

    @staticmethod
    def _axis_max_rpm_from_vel(gear_ratio: float, max_vel_rad_s: float, rpm_default_max: int) -> int:
        if max_vel_rad_s <= 0.0 or gear_ratio == 0.0:
            return int(rpm_default_max)
        rpm = abs(max_vel_rad_s) * abs(gear_ratio) * (60.0 / (2.0 * math.pi))
        return max(1, int(round(rpm)))

    @staticmethod
    def _axis_rpm_for_joint_speed(
        joint_speed_deg_s: float,
        gear_ratio: float,
        rpm_fallback: int,
        min_rpm: int = 1,
        max_rpm: int = 2000,
    ) -> int:
        if joint_speed_deg_s <= 0.0 or gear_ratio == 0.0:
            rpm = max(1, int(rpm_fallback))
            return int(min(max(rpm, int(min_rpm)), int(max_rpm)))
        rpm = abs(joint_speed_deg_s) * abs(gear_ratio) / 6.0
        rpm_i = int(round(rpm))
        return int(min(max(rpm_i, int(min_rpm)), int(max_rpm)))

    @staticmethod
    def _normalize_degrees(deg: float) -> float:
        return ((float(deg) + 180.0) % 360.0) - 180.0
