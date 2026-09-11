"""Safe smoke check for Arctos CAN hardware interface.

Prints axis conversion/rpm settings and optionally performs a connect/disconnect
probe without sending any motion commands.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot_tools.models.arctos.hardware_interface import ArctosCanHardwareInterface


def main() -> int:
    parser = argparse.ArgumentParser(description="Arctos hardware smoke check")
    parser.add_argument(
        "--joint-vel-deg-s",
        type=float,
        default=None,
        help="Target joint speed used for per-axis RPM scaling (deg/s).",
    )
    parser.add_argument(
        "--no-connect",
        action="store_true",
        help="Skip CAN connect probe and only print unit/rpm settings.",
    )
    args = parser.parse_args()

    hw = ArctosCanHardwareInterface(joint_velocity_default_deg_s=args.joint_vel_deg_s)

    print("Axis settings:")
    for i, axis in enumerate(hw._axes, start=1):
        print(
            f"  J{i}: can_id={axis.can_id}, gear_ratio={axis.gear_ratio:.4f}, "
            f"deg_to_counts={axis.deg_to_counts:.4f}, counts_to_deg={axis.counts_to_deg:.8f}, "
            f"command_rpm={axis.command_rpm}"
        )

    if args.no_connect:
        print("Connect probe skipped (--no-connect).")
        return 0

    ok = hw.connect()
    print(f"CAN connect: {ok}")
    if ok:
        hw.disconnect()
        print("Disconnected cleanly.")
        return 0
    print("Connect failed. Check CAN interface, permissions, and running hardware.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
