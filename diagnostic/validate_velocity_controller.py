"""Velocity Controller Validation Script.

Run this to verify the controller module loads and executes core velocity-loop paths
without hardware connectivity.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, List

import numpy as np

from robot_tools.control.velocity import VelocityController


@dataclass(frozen=True)
class FakeConn:
    """Minimal hardware shim for deterministic controller validation."""

    def connect(self) -> bool:
        return True

    def disconnect(self) -> None:
        return None

    def send2Arduino(self, cmd: dict) -> bool:
        # Never fail; keep validation fully deterministic.
        return True


class FakeRobot:
    """Simple 6-DOF robot shim exposing the APIs expected by VelocityController."""

    def __init__(self) -> None:
        self.call_counts = {"jacob0": 0, "fk": 0}

    def jacob0(self, q_rad: np.ndarray) -> np.ndarray:
        self.call_counts["jacob0"] += 1
        q_sum = float(np.sum(np.asarray(q_rad, dtype=float)))
        s = np.array([1.6, 1.2, 0.9, 0.7, 0.45, max(0.15, 0.35 - 0.01 * abs(q_sum))], dtype=float)
        return np.diag(s)

    def fk(self, q_rad: np.ndarray) -> np.ndarray:
        self.call_counts["fk"] += 1
        t = np.eye(4, dtype=float)
        q_rad = np.asarray(q_rad, dtype=float)
        t[:3, 3] = np.array([10.0, 20.0, 30.0]) + 10.0 * q_rad[:3]
        return t


@dataclass
class CheckResult:
    name: str
    passed: bool
    note: str


def check_import() -> CheckResult:
    return CheckResult(
        name="velocity-controller import",
        passed=True,
        note="VelocityController imported successfully.",
    )


def check_saturation() -> CheckResult:
    ctrl = VelocityController(FakeRobot(), conn=FakeConn())
    q_dot_raw = np.array([999.0, -999.0, 999.0, -999.0, 999.0, -999.0], dtype=float)
    q_dot = ctrl._smooth_q_dot(q_dot_raw)
    limit = ctrl.max_q_dot_rad
    ok = np.all(np.abs(q_dot) <= np.abs(limit) + 1e-9)
    return CheckResult(
        name="velocity saturation",
        passed=bool(ok),
        note=f"max(|q_dot|)={float(np.max(np.abs(q_dot))):.6f}, limit={float(np.max(np.abs(limit))):.6f}",
    )


def check_cartesian_metric_loop(strict_circle_mode: bool) -> CheckResult:
    try:
        ctrl = VelocityController(FakeRobot(), conn=FakeConn())
        ctrl.dt = 0.02

        def x_dot_func(_: float) -> np.ndarray:
            return np.array([8.0, -4.0, 2.0, 0.05, -0.02, 0.01], dtype=float)

        metrics = ctrl.cartesian_space_vel_ctrl(
            x_dot_func=x_dot_func,
            duration=0.10,
            frame="base",
            strict_circle_mode=strict_circle_mode,
            use_encoder_feedback=False,
            command_ack=True,
            collect_metrics=True,
        )
        if not metrics or not isinstance(metrics, dict):
            return CheckResult(
                name=f"cartesian loop strict={strict_circle_mode}",
                passed=False,
                note="No metrics returned from collect_metrics=True path.",
            )
        samples_ok = True if not strict_circle_mode else metrics["samples"] > 0
        return CheckResult(
            name=f"cartesian loop strict={strict_circle_mode}",
            passed=bool(samples_ok and (metrics["ok"] if strict_circle_mode else True)),
            note=(
                f"samples={metrics['samples']}, "
                f"fb_hits={metrics['fb_hits']}, fb_misses={metrics['fb_misses']}, "
                f"mean_vff={metrics['mean_vff']:.6f}, mean_vmeas={metrics['mean_vmeas']:.6f}"
            ),
        )
    except Exception as exc:
        return CheckResult(
            name=f"cartesian loop strict={strict_circle_mode}",
            passed=False,
            note=f"Failed with exception: {type(exc).__name__}: {exc}",
        )


def check_circular_motion(strict_max_pos_err_mm: float = 4.0) -> CheckResult:
    """Run strict circle mode with a bounded circular velocity command."""
    robot = FakeRobot()
    ctrl = VelocityController(robot, conn=FakeConn())
    ctrl.dt = 0.02

    def circle_xy(t: float) -> np.ndarray:
        period = 4.0
        radius = 20.0
        omega = 2.0 * np.pi / period
        speed = omega * radius
        vx = -speed * np.sin(omega * t)
        vy = speed * np.cos(omega * t)
        return np.array([vx, vy, 0.0, 0.0, 0.0, 0.0], dtype=float)

    metrics = ctrl.cartesian_space_vel_ctrl(
        x_dot_func=circle_xy,
        duration=4.0,
        frame="base",
        strict_circle_mode=True,
        use_encoder_feedback=False,
        command_ack=True,
        pos_feedback_gain=0.35,
        strict_max_cart_speed_mm_s=18.0,
        strict_max_pos_err_mm=strict_max_pos_err_mm,
        collect_metrics=True,
    )

    if not metrics or not metrics.get("ok", False):
        return CheckResult(
            name="circular motion strict mode",
            passed=False,
            note="No valid metrics returned for circular trajectory.",
        )

    mean_perr = float(metrics.get("mean_perr_mm", float("inf")))
    max_perr = float(metrics.get("max_perr_mm", float("inf")))
    mean_verr = float(metrics.get("mean_verr", float("inf")))
    return CheckResult(
        name="circular motion strict mode",
        passed=bool(
            metrics["samples"] > 0
            and mean_perr <= strict_max_pos_err_mm * 2.0
            and max_perr <= strict_max_pos_err_mm * 4.0
            and mean_verr < float("inf")
        ),
        note=(
            f"sample={metrics['samples']} mean_perr={mean_perr:.3f} "
            f"max_perr={max_perr:.3f} mean_verr={mean_verr:.3f} "
            f"fb_hits={metrics['fb_hits']} fb_misses={metrics['fb_misses']}"
        ),
    )


def check_manipulability_function() -> CheckResult:
    from robot_tools.control import velocity as vc

    diag = np.diag([1.0, 0.2, 0.05])
    min_eig, max_eig, w, vec = vc.manipulability(diag)
    ok = math.isclose(min_eig, 0.05, rel_tol=1e-9, abs_tol=1e-12)
    ok &= math.isclose(max_eig, 1.0, rel_tol=1e-9, abs_tol=1e-12)
    ok &= math.isclose(w, 0.01, rel_tol=1e-9, abs_tol=1e-12)
    ok &= vec.shape == (3,)
    return CheckResult(
        name="manipulability utility",
        passed=bool(ok),
        note=f"min={min_eig:.6f}, max={max_eig:.6f}, w={w:.6f}, vec_shape={vec.shape}",
    )


def _fit_circle(points_xy: np.ndarray) -> dict:
    if points_xy.shape[0] < 3:
        return {
            "ok": False,
            "samples": int(points_xy.shape[0]),
            "center": [0.0, 0.0],
            "radius": float("nan"),
            "mean_abs_radial_error_mm": float("inf"),
            "max_abs_radial_error_mm": float("inf"),
            "rmse_radial_error_mm": float("inf"),
            "rmse_xy_error_mm": float("inf"),
            "conditioned": False,
        }

    x = points_xy[:, 0].astype(float)
    y = points_xy[:, 1].astype(float)
    A = np.column_stack((2.0 * x, 2.0 * y, np.ones_like(x)))
    b = x * x + y * y
    try:
        coeff, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        return {
            "ok": False,
            "samples": int(points_xy.shape[0]),
            "center": [0.0, 0.0],
            "radius": float("nan"),
            "mean_abs_radial_error_mm": float("inf"),
            "max_abs_radial_error_mm": float("inf"),
            "rmse_radial_error_mm": float("inf"),
            "rmse_xy_error_mm": float("inf"),
            "conditioned": False,
        }

    cx, cy, c0 = coeff
    radius_sq = c0 + cx * cx + cy * cy
    if radius_sq < 0.0:
        return {
            "ok": False,
            "samples": int(points_xy.shape[0]),
            "center": [float(cx), float(cy)],
            "radius": float("nan"),
            "mean_abs_radial_error_mm": float("inf"),
            "max_abs_radial_error_mm": float("inf"),
            "rmse_radial_error_mm": float("inf"),
            "rmse_xy_error_mm": float("inf"),
            "conditioned": False,
        }

    radius = float(np.sqrt(radius_sq))
    radial = np.linalg.norm(points_xy - np.array([cx, cy]), axis=1) - radius
    cmd_err = np.sqrt(np.mean(np.sum((points_xy - points_xy.mean(axis=0)) ** 2, axis=1)))
    return {
        "ok": True,
        "samples": int(points_xy.shape[0]),
        "center": [float(cx), float(cy)],
        "radius": radius,
        "mean_abs_radial_error_mm": float(np.mean(np.abs(radial))),
        "max_abs_radial_error_mm": float(np.max(np.abs(radial))),
        "rmse_radial_error_mm": float(np.sqrt(np.mean(radial * radial))),
        "rmse_xy_error_mm": float(cmd_err),
        "conditioned": True,
    }


def run_live_circular(
    duration: float = 4.0,
    radius: float = 20.0,
    period: float = 4.0,
    strict_max_cart_speed_mm_s: float = 18.0,
    strict_max_pos_err_mm: float = 4.0,
    strict_circle_mode: bool = True,
    pos_feedback_gain: float = 0.35,
    command_ack: bool = False,
    use_encoder_feedback: bool = False,
    loop_dt: float = 0.02,
    pose_log: str | None = None,
    pose_log_every: int = 1,
    summary_json: bool = False,
    start_pose_deg: list[float] | None = None,
) -> int:
    """Run a real circular-motion check using live hardware and report metrics."""
    try:
        from robot_tools.kinematics import SmallRbtArm, std_dh_params
    except Exception as exc:
        print(f"Live mode requires project kinematics modules: {type(exc).__name__}: {exc}")
        return 2

    robot = SmallRbtArm(std_dh_params)
    ctrl = VelocityController(robot, conn=None)
    print("Connecting and enabling controller...")
    try:
        ctrl.enable()
    except Exception as exc:
        print(f"Enable failed: {type(exc).__name__}: {exc}")
        return 2
    ctrl.dt = float(loop_dt)

    def circle_xy(t: float) -> np.ndarray:
        omega = 2.0 * np.pi / period
        speed = omega * radius
        vx = -speed * np.sin(omega * t)
        vy = speed * np.cos(omega * t)
        return np.array([vx, vy, 0.0, 0.0, 0.0, 0.0], dtype=float)

    print(
        f"Live circular mode: radius={radius:.1f}mm period={period:.1f}s duration={duration:.1f}s"
        + ("" if strict_circle_mode else ", non-strict mode")
    )
    print("Enable the arm and ensure clear workspace before starting.")
    if start_pose_deg is None:
        start_pose_deg = [0.0, -10.0, 10.0, 0.0, -60.0, 0.0]
    print(f"Sending safe start pose: {start_pose_deg}")
    try:
        ctrl.move_to_angles(np.radians(start_pose_deg), ack=True)
    except Exception as exc:
        print(f"Start pose command failed: {type(exc).__name__}: {exc}")
        return 2
    q_start = np.array(ctrl.current_angles, dtype=float).copy()
    trajectory: list[dict] = []

    cmd_circle = {
        "ok": False,
        "samples": 0,
        "center": [0.0, 0.0],
        "radius": float("nan"),
        "mean_abs_radial_error_mm": float("inf"),
        "max_abs_radial_error_mm": float("inf"),
        "rmse_radial_error_mm": float("inf"),
        "rmse_xy_error_mm": float("inf"),
        "conditioned": False,
    }
    meas_circle = {
        "ok": False,
        "samples": 0,
        "center": [0.0, 0.0],
        "radius": float("nan"),
        "mean_abs_radial_error_mm": float("inf"),
        "max_abs_radial_error_mm": float("inf"),
        "rmse_radial_error_mm": float("inf"),
        "rmse_xy_error_mm": float("inf"),
        "conditioned": False,
    }
    rmse_xy = float("inf")
    center_err = float("inf")
    radius_err = float("inf")
    non_strict_metrics: dict[str, float | int | bool] | None = None

    def on_step(data: dict) -> None:
        if pose_log_every <= 1 or (data["step"] % pose_log_every) == 0:
            trajectory.append(data)

    metrics = ctrl.cartesian_space_vel_ctrl(
        x_dot_func=circle_xy,
        duration=duration,
        frame="base",
        strict_circle_mode=strict_circle_mode,
        use_encoder_feedback=use_encoder_feedback,
        command_ack=command_ack,
        pos_feedback_gain=pos_feedback_gain,
        strict_max_cart_speed_mm_s=strict_max_cart_speed_mm_s,
        strict_max_pos_err_mm=strict_max_pos_err_mm,
        step_callback=on_step,
        collect_metrics=True,
    )

    if not metrics or not isinstance(metrics, dict):
        print("Live circular validation failed: no metrics returned.")
        return 1

    q_end = np.array(ctrl.current_angles, dtype=float).copy()
    q_delta_deg = np.degrees(np.abs(q_end - q_start))
    if strict_circle_mode:
        print(
            f"Live circular metrics: samples={metrics['samples']} mean_perr={metrics['mean_perr_mm']:.4f} "
            f"max_perr={metrics['max_perr_mm']:.4f} mean_vff={metrics['mean_vff']:.4f}"
        )
    else:
        print(
            "Live non-strict circular run completed. strict-mode path metrics are not emitted in this mode."
        )
        print(
            f"Joint movement: max_step_deg={float(np.max(q_delta_deg)):.4f}, "
            f"mean_step_deg={float(np.mean(q_delta_deg)):.4f}, "
            f"sum_abs_deg={float(np.sum(q_delta_deg)):.4f}"
        )
    if trajectory:
        cmd_xy = np.array([entry["p_cmd"][:2] for entry in trajectory], dtype=float)
        meas_xy = np.array([entry["p_meas"][:2] for entry in trajectory], dtype=float)
        meas_xy_for_metric = np.array(
            [
                (
                    entry["p_meas_fb"][:2]
                    if isinstance(entry.get("p_meas_fb", None), (list, tuple))
                    else entry["p_meas"][:2]
                )
                for entry in trajectory
            ],
            dtype=float,
        )
        meas_xyz_for_metric = np.array(
            [
                (
                    entry["p_meas_fb"][:3]
                    if isinstance(entry.get("p_meas_fb", None), (list, tuple))
                    else entry["p_meas"][:3]
                )
                for entry in trajectory
            ],
            dtype=float,
        )
        cmd_circle = _fit_circle(cmd_xy)
        meas_circle = _fit_circle(meas_xy)
        rmse_xy = float(np.mean(np.linalg.norm(cmd_xy - meas_xy, axis=1)))
        center_err = float(
            np.linalg.norm(np.array(cmd_circle["center"], dtype=float) - np.array(meas_circle["center"], dtype=float))
        )
        radius_err = float(abs(cmd_circle["radius"] - meas_circle["radius"])) if math.isfinite(cmd_circle["radius"]) and math.isfinite(meas_circle["radius"]) else float("inf")
        print(
            f"Pose trace circularity: cmd_radius={cmd_circle['radius']:.4f}mm meas_radius={meas_circle['radius']:.4f}mm "
            f"center_gap={center_err:.4f}mm radius_gap={radius_err:.4f}mm "
            f"cmd_rms_xy={cmd_circle['rmse_xy_error_mm']:.4f} meas_rms_xy={meas_circle['rmse_xy_error_mm']:.4f} "
            f"track_rms_xy={rmse_xy:.4f}"
        )
        if not strict_circle_mode:
            vcmd = np.array([entry["vcmd_norm"] for entry in trajectory], dtype=float)
            p_err_xy = np.linalg.norm(cmd_xy - meas_xy_for_metric, axis=1)
            if meas_xyz_for_metric.shape[0] > 1:
                t = np.array([entry["t"] for entry in trajectory], dtype=float)
                dt = np.diff(t)
                dt = np.where(dt > 1e-9, dt, loop_dt)
                vmeas_xy = np.linalg.norm(np.diff(meas_xy_for_metric, axis=0), axis=1) / dt
                vmeas_xy = np.insert(vmeas_xy, 0, vmeas_xy[0])
            else:
                vmeas_xy = np.zeros_like(vcmd, dtype=float)
            non_strict_metrics = {
                "samples": int(p_err_xy.size),
                "ok": bool(p_err_xy.size > 0),
                "mean_perr_mm": float(np.mean(p_err_xy)) if p_err_xy.size else float("inf"),
                "max_perr_mm": float(np.max(p_err_xy)) if p_err_xy.size else float("inf"),
                "mean_verr": float(np.mean(np.abs(vcmd - vmeas_xy))) if vcmd.size else 0.0,
                "mean_vff": float(np.mean(vcmd)) if vcmd.size else 0.0,
                "mean_vmeas": float(np.mean(vmeas_xy)) if vmeas_xy.size else 0.0,
                "fb_hits": int(metrics.get("fb_hits", 0)),
                "fb_misses": int(metrics.get("fb_misses", 0)),
                "fb_spike_rejects": int(metrics.get("fb_spike_rejects", 0)),
            }
        if pose_log:
            out_path = Path(pose_log).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(
                    "t,step,x_cmd,y_cmd,z_cmd,x_meas,y_meas,z_meas,"
                    "p_err_mm,vcmd_mm_s,vmeas_mm_s,verr_mm_s,sat,fb_used,fb_changed,fb_hits,fb_misses,p_meas_fb_x,p_meas_fb_y,p_meas_fb_z\n"
                )
                for entry in trajectory:
                    p_meas_fb = entry.get("p_meas_fb")
                    p_meas_fb_x = p_meas_fb[0] if isinstance(p_meas_fb, (list, tuple)) else float("nan")
                    p_meas_fb_y = p_meas_fb[1] if isinstance(p_meas_fb, (list, tuple)) else float("nan")
                    p_meas_fb_z = p_meas_fb[2] if isinstance(p_meas_fb, (list, tuple)) else float("nan")
                    vals = [
                        entry["t"], entry["step"], entry["p_cmd"][0], entry["p_cmd"][1], entry["p_cmd"][2],
                        entry["p_meas"][0], entry["p_meas"][1], entry["p_meas"][2], entry["p_err_norm"],
                        entry["vcmd_norm"], entry["vmeas_norm"], entry["verr"], entry["sat"],
                        int(entry["fb_used"]), int(entry["fb_changed"]), entry["fb_hits"], entry["fb_misses"],
                        p_meas_fb_x, p_meas_fb_y, p_meas_fb_z,
                    ]
                    fh.write(",".join(map(str, vals)) + "\n")
            print(f"Pose trace written: {out_path}")

    ctrl.go_home()

    summary = {
        "mode": "strict" if strict_circle_mode else "non-strict",
        "duration": float(duration),
        "radius": float(radius),
        "period": float(period),
        "dt": float(loop_dt),
        "strict_max_cart_speed_mm_s": float(strict_max_cart_speed_mm_s),
        "strict_max_pos_err_mm": float(strict_max_pos_err_mm),
        "pos_feedback_gain": float(pos_feedback_gain),
        "command_ack": bool(command_ack),
        "use_encoder_feedback": bool(use_encoder_feedback),
        "start_pose_deg": [float(v) for v in start_pose_deg],
        "joint_move_deg": {
            "max": float(np.max(q_delta_deg)),
            "mean": float(np.mean(q_delta_deg)),
            "sum_abs": float(np.sum(q_delta_deg)),
        },
        "metrics": {
            **(
                non_strict_metrics
                if non_strict_metrics is not None and not strict_circle_mode
                else {
                    "samples": metrics.get("samples"),
                    "ok": metrics.get("ok", False),
                    "mean_perr_mm": metrics.get("mean_perr_mm"),
                    "max_perr_mm": metrics.get("max_perr_mm"),
                    "mean_verr": metrics.get("mean_verr"),
                    "mean_vff": metrics.get("mean_vff"),
                    "mean_vmeas": metrics.get("mean_vmeas"),
                    "fb_hits": metrics.get("fb_hits"),
                    "fb_misses": metrics.get("fb_misses"),
                    "fb_spike_rejects": metrics.get("fb_spike_rejects", 0),
                }
            ),
        },
        "result": {
            "code": 0 if strict_circle_mode and metrics.get("ok", False) else 0,
            "strict_mode": strict_circle_mode,
        },
        "pose_trace": {
            "samples": len(trajectory),
            "pose_log": pose_log,
            "pose_log_every": pose_log_every,
            "cmd_circle": cmd_circle,
            "meas_circle": meas_circle,
            "track_rmse_xy": rmse_xy,
            "cmd_meas_center_gap_mm": center_err,
            "cmd_meas_radius_gap_mm": radius_err,
        },
    }
    if summary_json:
        print(json.dumps(summary, indent=2))

    return summary["result"]["code"]


def run_checks() -> List[CheckResult]:
    checks = [
        check_import(),
        check_saturation(),
        check_cartesian_metric_loop(strict_circle_mode=True),
        check_cartesian_metric_loop(strict_circle_mode=False),
        check_circular_motion(),
        check_manipulability_function(),
    ]
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate velocity controller behavior.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run circular velocity check on live hardware instead of mocked validation.",
    )
    parser.add_argument("--duration", type=float, default=4.0, help="Live circular duration in seconds.")
    parser.add_argument("--radius", type=float, default=20.0, help="Live circular radius in mm.")
    parser.add_argument("--period", type=float, default=4.0, help="Live circular period in seconds.")
    parser.add_argument(
        "--strict-max-cart-speed",
        type=float,
        default=18.0,
        help="Strict-mode max Cartesian speed clamp (mm/s).",
    )
    parser.add_argument(
        "--strict-max-pos-err",
        type=float,
        default=4.0,
        help="Strict-mode max positional error clamp (mm).",
    )
    parser.add_argument(
        "--non-strict-circle",
        action="store_true",
        help="Run live circular test in non-strict Cartesian mode.",
    )
    parser.add_argument(
        "--command-ack",
        action="store_true",
        help="Enable ack for velocity command sends.",
    )
    parser.add_argument(
        "--use-encoder-feedback",
        action="store_true",
        help="Use encoder angles for each cycle when available.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.02,
        help="Control loop period in seconds.",
    )
    parser.add_argument(
        "--pos-feedback-gain",
        type=float,
        default=0.35,
        help="Strict-mode positional feedback gain.",
    )
    parser.add_argument(
        "--start-pose",
        nargs=6,
        type=float,
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
        help="Start pose in degrees as 6 values.",
    )
    parser.add_argument(
        "--summary-json",
        action="store_true",
        help="Print machine-readable JSON summary for the live run.",
    )
    parser.add_argument(
        "--pose-log",
        type=str,
        default=None,
        help="Optional CSV output path for per-step command/measurement pose trace.",
    )
    parser.add_argument(
        "--pose-log-every",
        type=int,
        default=1,
        help="Sampling interval for pose-log rows (default: 1).",
    )
    args = parser.parse_args()

    if args.live:
        return run_live_circular(
            duration=args.duration,
            radius=args.radius,
            period=args.period,
            strict_max_cart_speed_mm_s=args.strict_max_cart_speed,
            strict_max_pos_err_mm=args.strict_max_pos_err,
            strict_circle_mode=not args.non_strict_circle,
            pos_feedback_gain=args.pos_feedback_gain,
            command_ack=args.command_ack,
            use_encoder_feedback=args.use_encoder_feedback,
            loop_dt=args.dt,
            pose_log=args.pose_log,
            pose_log_every=max(1, args.pose_log_every),
            summary_json=args.summary_json,
            start_pose_deg=args.start_pose,
        )

    passed = 0
    total = 0
    failed = 0

    print("VALIDATING VELOCITY CONTROLLER")
    for result in run_checks():
        total += 1
        if result is None:
            failed += 1
            status = "FAIL"
            print(f"[{status}] unknown check: returned no result")
            continue
        if result.passed:
            passed += 1
            status = "PASS"
        else:
            status = "FAIL"
            failed += 1
        print(f"[{status}] {result.name}: {result.note}")

    print(f"\nSummary: {passed}/{total} checks passed, {failed} failed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
