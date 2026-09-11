"""Pick-and-place task planning utilities.

These helpers belong at the task layer rather than inside controllers or demo
scripts because they compose kinematics primitives into application-level
grasp/approach/retreat plans.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R


def make_pose(position, rpy_deg):
    """Create a 4x4 homogeneous transform from mm position and XYZ RPY degrees."""
    pose = np.eye(4)
    pose[:3, :3] = R.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
    pose[:3, 3] = np.asarray(position, dtype=float)
    return pose


def grasp_pose(object_pose, tool_offset_pose):
    """Compose an object pose with a flange/TCP offset pose."""
    return np.asarray(object_pose, dtype=float) @ np.asarray(tool_offset_pose, dtype=float)


def offset_along_tool_axis(pose, distance, axis="z"):
    """Translate a pose along one of its local tool axes."""
    axis_map = {"x": 0, "y": 1, "z": 2}
    if axis not in axis_map:
        raise ValueError("axis must be one of 'x', 'y', or 'z'")
    shifted = np.array(pose, dtype=float, copy=True)
    shifted[:3, 3] += shifted[:3, axis_map[axis]] * float(distance)
    return shifted


def create_approach_pose(grasp_pose_matrix, distance, tool_axis="z", direction=-1.0):
    """Create a pre-grasp pose by offsetting along a local tool axis.

    By default this follows the common industrial convention where the tool
    approaches along its negative Z axis toward the grasp pose.
    """
    return offset_along_tool_axis(grasp_pose_matrix, float(direction) * float(distance), axis=tool_axis)


def compute_approach_pose(T_target, approach_vec_target, offset=50.0):
    """Construct a TCP pose offset from a target along a target-frame approach vector."""
    T_target = np.asarray(T_target, dtype=float)
    approach_vec_target = np.asarray(approach_vec_target, dtype=float)
    if T_target.shape != (4, 4):
        raise ValueError("T_target must be a 4x4 homogeneous transform.")
    if approach_vec_target.shape != (3,):
        raise ValueError("approach_vec_target must be a 3-vector.")

    norm = np.linalg.norm(approach_vec_target)
    if norm < 1e-9:
        raise ValueError("approach_vec_target must be non-zero.")

    R_target = T_target[:3, :3]
    p_target = T_target[:3, 3]
    approach_vec_base = R_target @ (approach_vec_target / norm)
    z_tcp = -approach_vec_base

    world_up = np.array([0.0, 0.0, 1.0])
    x_tcp = np.cross(world_up, z_tcp)
    if np.linalg.norm(x_tcp) < 1e-6:
        world_up = np.array([0.0, 1.0, 0.0])
        x_tcp = np.cross(world_up, z_tcp)
    x_tcp /= np.linalg.norm(x_tcp)
    y_tcp = np.cross(z_tcp, x_tcp)

    T_tcp = np.eye(4)
    T_tcp[:3, :3] = np.column_stack((x_tcp, y_tcp, z_tcp))
    T_tcp[:3, 3] = p_target + float(offset) * approach_vec_base
    return T_tcp


def plan_pick_and_place_transforms(
    object_pose,
    place_pose,
    *,
    tool_offset_pose,
    approach_distance,
    retreat_distance,
    tool_axis="z",
    approach_direction=-1.0,
    retreat_direction=1.0,
):
    """Return standard pick/place waypoint transforms."""
    grasp = grasp_pose(object_pose, tool_offset_pose)
    approach = create_approach_pose(
        grasp,
        approach_distance,
        tool_axis=tool_axis,
        direction=approach_direction,
    )
    retreat = offset_along_tool_axis(grasp, retreat_direction * retreat_distance, axis=tool_axis)

    place = grasp_pose(place_pose, tool_offset_pose)
    pre_place = create_approach_pose(
        place,
        approach_distance,
        tool_axis=tool_axis,
        direction=approach_direction,
    )
    post_place = offset_along_tool_axis(place, retreat_direction * retreat_distance, axis=tool_axis)
    return {
        "approach": approach,
        "grasp": grasp,
        "retreat": retreat,
        "pre_place": pre_place,
        "place": place,
        "post_place": post_place,
    }


def plan_pick_and_place_joints(
    object_pose,
    place_pose,
    robot,
    *,
    tool_offset_pose,
    approach_distance,
    retreat_distance,
    tool_axis="z",
    approach_direction=-1.0,
    retreat_direction=1.0,
):
    """Solve IK for a standard pick/place waypoint sequence."""
    waypoints = plan_pick_and_place_transforms(
        object_pose,
        place_pose,
        tool_offset_pose=tool_offset_pose,
        approach_distance=approach_distance,
        retreat_distance=retreat_distance,
        tool_axis=tool_axis,
        approach_direction=approach_direction,
        retreat_direction=retreat_direction,
    )
    ordered_names = ["approach", "grasp", "retreat", "pre_place", "place", "post_place"]
    return [robot.ik_tcp(waypoints[name]) for name in ordered_names]
