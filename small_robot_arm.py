from time import sleep, perf_counter
import logging
import numpy as np
# import pyvista
# preferred - use absolute imports for package structure
from robot_tools.kinematics import (
    ArctosArm,
    mdh_params,
    mdh_tbl,
    apply_urdf_tool_correction,
)
from robot_tools.kinematics.mdh_table import mdh_fkine_ros, mdh_ikine_ros
from robot_tools.control import PositionController
from robot_tools.misc.signal_handler import setup_signal_handler
from robot_tools.planning import Interp

from roboticstoolbox import DHRobot
from spatialmath import SE3
import sys

# from scipy.spatial.transform import Rotation as R
# from scipy.interpolate import CubicSpline

"""
todo:
    1. Gimbal Lock: A potential issue with Euler angles is "gimbal lock," where you lose a degree of freedom. This can happen when the second rotation (around the Y-axis in Z-Y-Z) is 90 degrees.
        convert t to quaternion and convert it back then pass it to ik.
    2. ik needs to take offset into account since dh alreay has offset?
    3. sigularities, numberical instability.
    5. add ai onto it.
    7. ar4 or ar4-mk3
    8. reachable workspace
    9. from a point to b point, may have mutilple soultions from ik. choose minimum thetas
    10. research spatialmath
    13. ik takes desired pose of end-effector frame relative to the world frame.
    14. ik and fk must take world frame and end-effector frame into consideration.
    always use np.array coz it can represent any number of dimensions (vectors, matrices, tensors, etc.).
    15. minimizing joint movement.
Create a Virtual Environment
python -m venv myenv
source myenv/bin/activate  # Linux/macOS
"""

# controller = FeedforwardController(robot)
# controller.enable_compensation(gravity=True, friction=True)

# # Move with compensation
# controller.move_to_angles_with_compensation((10, 20, 30, 0, 0, 0), duration=3.0)

# # Tune parameters
# controller.set_compensation_parameters(gravity_scale=0.9)


# arctos_arm = None  # Declare at module level

def main() -> None:
    logging.basicConfig()
    np.set_printoptions(precision=2, suppress=True)

    # RTB model from the modified-DH table. It uses the official base frame and joint angles;
    # go through mdh_fkine_ros / mdh_ikine_ros to compare with ArctosArm (ROS frame / joints).
    smRobot = DHRobot(mdh_tbl, name="arctos")
    apply_urdf_tool_correction(smRobot)
    print("Reach of the robot:", smRobot.reach)
    print("nbranches", smRobot.nbranches)
    # smRobot.islimit([0, 0, -4, 4, 0, 0])
    print("is spherical:", smRobot.isspherical())
    # Robot kinematics as an elemenary transform sequence
    smRobot.ets()

    # create an instance of the robotarm.
    arctos_arm = ArctosArm(mdh_params)
    controller = PositionController(arctos_arm)
    interp = Interp()
    # Set up signal handler for graceful exit on Ctrl+C
    setup_signal_handler(controller)

    # these values derived from fig 10 of my smallrobotarm notebook
    """move to rest angles at begining won't work coz 1. the motors don't have encoder. 2. If your robot uses incremental encoders, it loses its position when power is cycled or the program is restarted.
    Solution: Implement homing at startup using absolute encoders or external reference sensors.e motors have no encoder to record previous angles.
    """

    # zero positon (see fig1)
    zero_j = (0, 0, 0, 0, 0, 0)
    T = mdh_fkine_ros(smRobot, np.radians(zero_j))
    j_q, j = mdh_ikine_ros(smRobot, T, q0_ros=np.zeros(smRobot.n), ilimit=200, slimit=100)
    if j_q is None:
        raise RuntimeError("Zero-pose IK failed.")
    t_chk = mdh_fkine_ros(smRobot, j_q)
    pos_err = np.linalg.norm(t_chk[:3, 3] - T[:3, 3])
    ori_err = np.linalg.norm(t_chk[:3, :3] - T[:3, :3])
    if pos_err > 1e-3 or ori_err > 1e-6:
        raise RuntimeError(
            f"Zero-pose IK residual too large: pos_err={pos_err:.6f} mm, ori_err={ori_err:.6e}"
        )
    controller.robot_init_angles = tuple(float(v) for v in j_q)
    controller.robot_rest_angles = controller.robot_init_angles
    controller.current_angles = controller.robot_init_angles
    controller.move_to_angles(j_q, header="g", ack=True)
    print(f"zero joint pose: {arctos_arm.T2Pose(arctos_arm.fk(zero_j))}")

    # there must be a delay here right after sieal is initialized
    sleep(1)  # don't remove this line!!!
    controller.enable()  # enable the robot arm
    sleep(1)
    # calibration
    # arctos_arm.calibrate()
    # arctos_arm.conn._event_ok2send.clear()
    # print("[DEBUG] Waiting for ack...")
    # sleep(2)

    # T = arctos_arm.fk(arctos_arm.robot_rest_angles)
    # print(f"rest pose: {arctos_arm.T2Pose(T)}")

    """
    these end-effector posese are wrt frame{0}
    initially, think of the orientation in rotation matrix is easier to understand:
        suppose you wnat the end-effector's X-axis to point in the opposite direction of the base frame's X-axis,
        and the Y and Z axes to be aligned. rotation_matrix = np.array([
        [-1, 0, 0],
        [0, 1, 0],
        [0, 0, 1]
        ])
        then convert the R into degrees in 'ZYZ' sequence
    """
    # Build a conservative flange-space showcase path anchored to the real home
    # pose and sized to the published workspace envelope (units in mm).
    home_pose = arctos_arm.T2Pose(arctos_arm.fk(zero_j))
    home_flange_pose = np.array(arctos_arm.T2Pose(arctos_arm.fk_flange(zero_j)), dtype=np.float64)
    hx, hy, hz, ha, hb, hc = home_flange_pose

    min_showcase_z = max(hz - 10.0, 90.0)
    max_showcase_z = hz + 110.0

    def safe_pose(dx, dy, dz, da=0.0, db=0.0, dc=0.0):
        z = float(np.clip(hz + dz, min_showcase_z, max_showcase_z))
        return (
            hx + dx,
            hy + dy,
            z,
            ha + da,
            hb + db,
            hc + dc,
        )

    poses0 = np.array(
        [
            safe_pose(0.0, 0.0, 0.0),
            safe_pose(12.0, 0.0, 34.0, -0.04, 0.05, 0.06),
            safe_pose(26.0, 16.0, 60.0, -0.10, 0.08, 0.12),
            safe_pose(42.0, 34.0, 82.0, -0.16, 0.10, 0.20),
            safe_pose(58.0, 56.0, 98.0, -0.24, 0.10, 0.30),
            safe_pose(72.0, 78.0, 104.0, -0.30, 0.08, 0.40),
            safe_pose(80.0, 92.0, 90.0, -0.34, 0.06, 0.50),
            safe_pose(76.0, 96.0, 66.0, -0.36, 0.02, 0.56),
            safe_pose(62.0, 84.0, 42.0, -0.32, -0.02, 0.50),
            safe_pose(40.0, 60.0, 24.0, -0.24, -0.06, 0.36),
            safe_pose(14.0, 28.0, 16.0, -0.14, -0.06, 0.20),
            safe_pose(-14.0, -6.0, 22.0, -0.04, -0.04, 0.06),
            safe_pose(-38.0, -40.0, 40.0, 0.04, 0.00, -0.04),
            safe_pose(-58.0, -68.0, 62.0, 0.12, 0.04, -0.14),
            safe_pose(-72.0, -88.0, 84.0, 0.18, 0.08, -0.24),
            safe_pose(-78.0, -96.0, 98.0, 0.24, 0.10, -0.32),
            safe_pose(-70.0, -90.0, 88.0, 0.22, 0.10, -0.28),
            safe_pose(-50.0, -68.0, 64.0, 0.16, 0.08, -0.18),
            safe_pose(-24.0, -34.0, 34.0, 0.08, 0.06, -0.08),
            safe_pose(0.0, 0.0, 14.0, 0.04, 0.04, 0.04),
            safe_pose(0.0, 0.0, 0.0, 0.12, -0.04, 0.20),
            safe_pose(0.0, 0.0, 0.0, 0.20, -0.08, 0.38),
            safe_pose(0.0, 0.0, 0.0, 0.08, 0.08, 0.54),
            safe_pose(0.0, 0.0, 0.0, -0.08, 0.10, 0.34),
            safe_pose(0.0, 0.0, 0.0, -0.16, 0.04, 0.12),
            safe_pose(0.0, 0.0, 0.0, -0.06, -0.04, -0.06),
            safe_pose(0.0, 0.0, 0.0),
        ],
        dtype=np.float64,
    )

    # T_inter_poses=[]
    # # Loop through consecutive pairs and interpolate
    # for i in range(len(poses0) - 1):
    #     start_pose = arctos_arm.pose2T(poses0[i])
    #     end_pose = arctos_arm.pose2T(poses0[i + 1])

    #     T_inter_poses.append(start_pose)  # Keep the original
    #     interpolated = interp.interpolate_poses(SE3(start_pose), SE3(end_pose), num_poses=5)
    #     T_inter_poses.extend(interpolated)

    # # Append the final pose
    # T_inter_poses.append(arctos_arm.pose2T(poses0[-1]))

    # Build trajectory from legacy flange waypoints, then convert to TCP targets.
    T_flange_waypoints = [arctos_arm.pose2T(pose) for pose in poses0]
    T_waypoints = [arctos_arm.flange_to_tcp(T_flange) for T_flange in T_flange_waypoints]
    T_se3_waypoints = [SE3(T) for T in T_waypoints]

    # Smooth directly between waypoints
    T_smooth_poses = interp.smooth_pose_path(T_se3_waypoints, alpha=0.3)

    q = (1.2915, 0.0349, 0.75, 0.29655, 1.16877, -1.3955)
    myfk=arctos_arm.fk(q)
    fk = mdh_fkine_ros(smRobot, q)  # same ROS frame / joints as arctos_arm.fk (DH link lengths differ by a few mm)

    q_seed = np.zeros(smRobot.n, dtype=float)

    for T_se3 in T_se3_waypoints: # T_smooth_poses:
        # poses' coordiation system is end-effector's wrt world frame.
        # T_0E = arctos_arm.pose2T(pose, seq="zyz")

        # euler angles ZYZ according to smallrobot arm's demo
        # my_kine_j = arctos_arm.ik(T_se3.A)
               
        # Prefer the project IK (URDF-consistent frame handling + multi-start).
        kine_j = arctos_arm.ik(T_se3.A)

        # Fallback to RTB solver if needed.
        if kine_j is None:
            seeds = [q_seed, np.zeros(smRobot.n), np.ones(smRobot.n)]
            ik_sol = None
            for seed in seeds:
                q_cand, cand = mdh_ikine_ros(smRobot, T_se3.A, q0_ros=seed, ilimit=500, slimit=200)
                if q_cand is None:
                    continue
                t_chk = mdh_fkine_ros(smRobot, q_cand)
                pos_err = np.linalg.norm(t_chk[:3, 3] - T_se3.A[:3, 3])
                ori_err = np.linalg.norm(t_chk[:3, :3] - T_se3.A[:3, :3])
                if pos_err <= 5.0 and ori_err <= 1e-2:
                    ik_sol = q_cand
                    break
            if ik_sol is None:
                print("IK solution failed!!!")
                continue
            kine_j = ik_sol

        kine_j = np.array(kine_j, dtype=float)
        q_seed = kine_j.copy()

        # cross comparison of ik results from both libraries
        # myfk_T = arctos_arm.fk(kine_j)
        # fkine_T = smRobot.fkine(np.radians(my_kine_j))
        # if not np.allclose(fkine_T.A, myfk_T, rtol=1e-2, atol=1e-2):
        #     print(myfk_T)
        #     print(fkine_T.A)
        #     raise ValueError("T and myfk_T are not close")
        
        # Just move directly - poses are already well-planned
        controller.move_to_angles(kine_j, header="g", ack=True)

        # print(kine_j.round(2))

        # diff = np.linalg.norm(np.array(kine_j) - np.array(controller.current_angles))
        # steps = min(20, max(5, int(diff / 10 * 10)))  # Scale reasonably (5 deg per step)s = int(diff * 10)  # 10 steps per radian of total joint-space distance

        # # linear_joint_path = interp.generate_linear_path_in_js(controller.                   current_angles, kine_j, steps)

        # # Step 1: Optimize for manipulability (avoid singularities)
        # path_optimizer = PathOptimizer(smRobot)
        # joint_path_safe = path_optimizer.optimize_manipulability_path(linear_joint_path, min_manipulability=0.05)

        # # Step 2: Align with inertia-based "easy" direction (energy efficiency)
        # M = arctos_arm.inertia(np.radians(kine_j))  # 6x6 joint-space inertia matrix
        # eigvals, eigvecs = np.linalg.eig(M)
        # easy_direction = eigvecs[:, np.argmin(eigvals)]  # Minimum inertia direction
        # joint_path_final = path_optimizer.align_path_to_vector(joint_path_safe, easy_direction, strength=0.3)

        # print(f"Path optimization: {len(linear_joint_path)} → {len(joint_path_safe)} → {len(joint_path_final)} points")

        # for angles in joint_path_final:
        #     controller.move_to_angles(angles, header="g", ack=True)

    input("Press Enter to continue...")
    controller.go_home()
    print("THREAD TERMINATED!")

if __name__ == "__main__":
    sys.exit(main())
