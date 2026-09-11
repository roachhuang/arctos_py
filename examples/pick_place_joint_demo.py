"""Joint-space pick-and-place demo."""

from time import sleep

import numpy as np

from robot_tools.control.position import PositionController
from robot_tools.models.arctos import SmallRbtArm
from robot_tools.kinematics import std_dh_params
from robot_tools.misc.signal_handler import setup_signal_handler
from robot_tools.tasks import (
    create_approach_pose,
    grasp_pose,
    make_pose,
    offset_along_tool_axis,
    plan_pick_and_place_joints,
)

GRIPPER_OFFSET = [0.0, 0.0, 50.0]
GRIPPER_RPY = [90, 0, 0]
APPROACH_DIST = 50.0
RETREAT_DIST = 50.0
WORKSPACE_BOUNDS = [[-500, 500], [-500, 500], [0, 1000]]


def check_workspace_bounds(pose):
    """Check if pose is within workspace bounds (mm)."""
    pos = pose[:3, 3]
    if not all(WORKSPACE_BOUNDS[i][0] <= pos[i] <= WORKSPACE_BOUNDS[i][1] for i in range(3)):
        raise ValueError(f"Pose {pos} outside workspace bounds {WORKSPACE_BOUNDS}")


def plan_pick_and_place(object_pose, place_pose, robot):
    """Generate IK joint sequences for pick-and-place with industrial standard approach."""
    offset_pose = make_pose(GRIPPER_OFFSET, GRIPPER_RPY)
    grasp = grasp_pose(object_pose, offset_pose)
    place = grasp_pose(place_pose, offset_pose)
    for pose in (
        create_approach_pose(grasp, APPROACH_DIST, direction=1.0),
        grasp,
        offset_along_tool_axis(grasp, RETREAT_DIST, axis="z"),
        create_approach_pose(place, APPROACH_DIST, direction=1.0),
        place,
        offset_along_tool_axis(place, RETREAT_DIST, axis="z"),
    ):
        check_workspace_bounds(pose)
    return plan_pick_and_place_joints(
        object_pose,
        place_pose,
        robot,
        tool_offset_pose=offset_pose,
        approach_distance=APPROACH_DIST,
        retreat_distance=RETREAT_DIST,
        tool_axis="z",
        approach_direction=1.0,
        retreat_direction=1.0,
    )


def main() -> int:
    custom_robot = SmallRbtArm(std_dh_params)
    controller = PositionController(custom_robot)
    setup_signal_handler(controller)
    sleep(1)
    controller.enable()
    sleep(1)

    controller.move_to_angles([0.0] * 6)
    sleep(3)

    x_object = custom_robot.pose2T((250, 0.0, 52, 0.0, 0.0, 0.0))
    x_place = custom_robot.pose2T((180, 180, 52, 0.0, 0.0, np.radians(90.0)))

    joint_seq = plan_pick_and_place(x_object, x_place, robot=custom_robot)

    for i, q in enumerate(joint_seq):
        print(f"Waypoint {i + 1}: {np.round(q, 3)}")
        controller.move_to_angles(q)

    sleep(3)
    controller.go_home()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
