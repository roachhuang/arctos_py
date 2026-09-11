"""Jacobian velocity-control demo entrypoint."""

import sys
from time import sleep

import numpy as np

from robot_tools.control import VelocityController
from robot_tools.misc.signal_handler import setup_signal_handler
from robot_tools.models.arctos import SmallRbtArm
from robot_tools.kinematics import std_dh_params
from robot_tools.planning.motion_patterns import MotionPatterns


def main() -> int:
    custom_robot = SmallRbtArm(std_dh_params)
    controller = VelocityController(custom_robot, max_joint_vel_deg_s=90.0)
    motion = MotionPatterns()
    setup_signal_handler(controller)
    sleep(1)
    controller.enable()
    sleep(1)
    controller.dt = 0.05
    controller.min_stream_joint_vel_deg_s = 5.0

    x_dot = np.array([20.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    start_angles = (0.0, -10.0, 10.0, 0.0, -60.0, 0.0)
    controller.move_to_angles(np.radians(np.array(start_angles, dtype=float)), ack=True)
    sleep(1)

    input("Press Enter to run base +X velocity test...")
    controller.cartesian_space_vel_ctrl(
        x_dot_func=lambda t: x_dot,
        duration=2,
        frame="base",
    )

    input("Press Enter to run circular velocity test...")
    controller.cartesian_space_vel_ctrl(
        x_dot_func=lambda t: motion.fourier_circle(t, radius=30.0, period=30.0, harmonics=1),
        duration=30,
        frame="base",
        strict_circle_mode=True,
        use_encoder_feedback=True,
        command_ack=False,
        pos_feedback_gain=0.30,
        strict_max_cart_speed_mm_s=8.0,
        strict_max_pos_err_mm=8.0,
    )

    controller.go_init()
    input("Press Enter to continue Zigzag pattern...")
    controller.cartesian_space_vel_ctrl(
        x_dot_func=lambda t: motion.zigzag(t, side_length=40, period=30.0),
        duration=30.0,
    )

    input("Press Enter to go home...")
    controller.go_home()
    return 0


if __name__ == "__main__":
    sys.exit(main())
