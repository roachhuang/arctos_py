from time import sleep, perf_counter
import logging
import numpy as np
# import pyvista
# preferred - use absolute imports for package structure
from robot_tools.kinematics import (
    SmallRbtArm,
    std_dh_params,
    std_dh_tbl,
    apply_urdf_tool_correction,
)
from robot_tools.controller import PositionController
from robot_tools.trajectory import Interp
from robot_tools.trajectory.path_optimizer import PathOptimizer
from robot_tools.misc.signal_handler import setup_signal_handler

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

from robot_tools.controller import FeedforwardController

# controller = FeedforwardController(robot)
# controller.enable_compensation(gravity=True, friction=True)

# # Move with compensation
# controller.move_to_angles_with_compensation((10, 20, 30, 0, 0, 0), duration=3.0)

# # Tune parameters
# controller.set_compensation_parameters(gravity_scale=0.9)


# smallRobotArm = None  # Declare at module level

def main() -> None:
    logging.basicConfig()
    np.set_printoptions(precision=2, suppress=True)

    # Create a custom robot object based on my DH parameters for std dh tbl.
    smRobot = DHRobot(std_dh_tbl, name="arctos")
    apply_urdf_tool_correction(smRobot)
    print("Reach of the robot:", smRobot.reach)
    print("nbranches", smRobot.nbranches)
    # smRobot.islimit([0, 0, -4, 4, 0, 0])
    print("is spherical:", smRobot.isspherical())
    # Robot kinematics as an elemenary transform sequence
    smRobot.ets()

    # create an instance of the robotarm.
    smallRobotArm = SmallRbtArm(std_dh_params)
    controller = PositionController(smRobot)
    interp = Interp()
    # Set up signal handler for graceful exit on Ctrl+C
    setup_signal_handler(controller)

    # these values derived from fig 10 of my smallrobotarm notebook
    """move to rest angles at begining won't work coz 1. the motors don't have encoder. 2. If your robot uses incremental encoders, it loses its position when power is cycled or the program is restarted.
    Solution: Implement homing at startup using absolute encoders or external reference sensors.e motors have no encoder to record previous angles.
    """

    # zero positon (see fig1)
    zero_j = (0, 0, 0, 0, 0, 0)
    T = smRobot.fkine(np.radians(zero_j))
    j = smRobot.ikine_LM(SE3(T), q0=np.zeros(smRobot.n), ilimit=200, slimit=100)
    if not j.success:
        raise RuntimeError("Zero-pose IK failed.")
    t_chk = smRobot.fkine(j.q).A
    pos_err = np.linalg.norm(t_chk[:3, 3] - T.A[:3, 3])
    ori_err = np.linalg.norm(t_chk[:3, :3] - T.A[:3, :3])
    if pos_err > 1e-3 or ori_err > 1e-6:
        raise RuntimeError(
            f"Zero-pose IK residual too large: pos_err={pos_err:.6f} mm, ori_err={ori_err:.6e}"
        )
    controller.move_to_angles(j.q, header="g", ack=True)
    print(f"zero joint pose: {smallRobotArm.T2Pose(T.A)}")

    # there must be a delay here right after sieal is initialized
    sleep(1)  # don't remove this line!!!
    controller.enable()  # enable the robot arm
    sleep(1)
    # calibration
    # smallRobotArm.calibrate()
    # smallRobotArm.conn._event_ok2send.clear()
    # print("[DEBUG] Waiting for ack...")
    # sleep(2)

    # T = smallRobotArm.fk(smallRobotArm.robot_rest_angles)
    # print(f"rest pose: {smallRobotArm.T2Pose(T)}")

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
    # end-effector pose = the position and orientation of the robot's last link (often frame 6) relative to the robot's base frame (frame 0).
    home_pose = smallRobotArm.T2Pose(T.A)

    poses0 = np.array(
        [
            # Home (x, y, z, ZYZ Euler in rad)
            #(-0.0000, -284.2400, 568.5601, 0.0, 0.000000, 0.000000),
            (258, -67, 367, 0.360, 1.042, 1.780),
            # Smooth wrist-active showcase to excite J4/J5/J6
            # (1.9151, -287.2627, 573.8174, 1.051444, 0.168471, -1.052569),
            # (3.8691, -290.1662, 579.0181, 1.043408, 0.335634, -1.061411),
            # (5.8598, -292.9497, 584.1603, 1.029802, 0.500133, -1.080938),
            # (7.8126, -292.9042, 584.1603, 0.389317, 0.270210, -0.391110),
            # (9.7651, -292.8456, 584.1603, -0.726787, 0.336793, 0.773603),
            # (11.7172, -292.7740, 584.1603, -1.124646, 0.609346, 1.221696),
            # (11.8097, -295.0842, 556.0029, -1.432592, 0.121137, 1.474369),
            # (11.7817, -294.3860, 527.7593, 2.170509, 0.385928, -2.129040),
            # (11.6337, -290.6872, 499.7507, 2.149931, 0.875769, -2.050941),
            # (11.6337, -290.6872, 499.7507, 2.383647, 0.617244, -2.365496),
            # (11.6337, -290.6872, 499.7507, 2.887518, 0.449248, -2.944462),
            # (11.6337, -290.6872, 499.7507, -2.713956, 0.480187, 2.583352),
            # (9.8062, -294.0771, 523.3593, -2.614359, 0.305248, 2.580693),
            # (7.8771, -295.3208, 547.1709, -2.338359, 0.119774, 2.354759),
            # (5.8889, -294.4073, 570.9927, -0.099837, 0.100497, 0.119337),
            # (3.8807, -291.0355, 570.2284, -0.099743, 0.066999, 0.112855),
            # (1.9177, -287.6461, 569.4176, -0.099687, 0.033500, 0.106298),
            # Back Home
            (-0.0000, -284.2400, 568.5601, 0.000000, 0.000000, 0.000000),
        ],
        dtype=np.float64,
    )

    # T_inter_poses=[]
    # # Loop through consecutive pairs and interpolate
    # for i in range(len(poses0) - 1):
    #     start_pose = smallRobotArm.pose2T(poses0[i])
    #     end_pose = smallRobotArm.pose2T(poses0[i + 1])

    #     T_inter_poses.append(start_pose)  # Keep the original
    #     interpolated = interp.interpolate_poses(SE3(start_pose), SE3(end_pose), num_poses=5)
    #     T_inter_poses.extend(interpolated)

    # # Append the final pose
    # T_inter_poses.append(smallRobotArm.pose2T(poses0[-1]))

    # Build trajectory with only waypoints
    T_waypoints = [smallRobotArm.pose2T(pose) for pose in poses0]
    T_se3_waypoints = [SE3(T) for T in T_waypoints]

    # Smooth directly between waypoints
    T_smooth_poses = interp.smooth_pose_path(T_se3_waypoints, alpha=0.3)

    q = (1.2915, 0.0349, 0.75, 0.29655, 1.16877, -1.3955)
    myfk=smallRobotArm.fk(q)
    fk= smRobot.fkine(q).A

    q_seed = np.zeros(smRobot.n, dtype=float)

    for T_se3 in T_se3_waypoints: # T_smooth_poses:
        # poses' coordiation system is end-effector's wrt world frame.
        # T_0E = smallRobotArm.pose2T(pose, seq="zyz")

        # euler angles ZYZ according to smallrobot arm's demo
        # my_kine_j = smallRobotArm.ik(T_se3.A)
               
        # Prefer the project IK (URDF-consistent frame handling + multi-start).
        kine_j = smallRobotArm.ik(T_se3.A)

        # Fallback to RTB solver if needed.
        if kine_j is None:
            seeds = [q_seed, np.zeros(smRobot.n), np.ones(smRobot.n)]
            ik_sol = None
            for seed in seeds:
                cand = smRobot.ikine_LM(SE3(T_se3), q0=seed, ilimit=500, slimit=200)
                q_cand = cand.q
                t_chk = smRobot.fkine(q_cand).A
                pos_err = np.linalg.norm(t_chk[:3, 3] - T_se3.A[:3, 3])
                ori_err = np.linalg.norm(t_chk[:3, :3] - T_se3.A[:3, :3])
                if pos_err <= 5.0 and ori_err <= 1e-2:
                    ik_sol = cand
                    break
            if ik_sol is None:
                print("IK solution failed!!!")
                continue
            kine_j = ik_sol.q

        kine_j = np.array(kine_j, dtype=float)
        q_seed = kine_j.copy()

        # cross comparison of ik results from both libraries
        # myfk_T = smallRobotArm.fk(kine_j)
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
        # M = smallRobotArm.inertia(np.radians(kine_j))  # 6x6 joint-space inertia matrix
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
