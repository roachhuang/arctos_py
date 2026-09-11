import unittest
import numpy as np
from scipy.spatial.transform import Rotation as R

from robot_tools.kinematics.robotarm_class import SmallRbtArm
from robot_tools.kinematics.std_dh_table import std_dh_params


class TestArctosNumericIK(unittest.TestCase):
    def setUp(self):
        self.robot = SmallRbtArm(std_dh_params)

    def _pose_error(self, t_a, t_b):
        pos_err_mm = np.linalg.norm(t_a[:3, 3] - t_b[:3, 3])
        r_err = t_a[:3, :3].T @ t_b[:3, :3]
        ori_err_deg = np.degrees(np.linalg.norm(R.from_matrix(r_err).as_rotvec()))
        return pos_err_mm, ori_err_deg

    def _assert_round_trip(self, joints_rad, pos_tol_mm=2.0, ori_tol_deg=2.0):
        t_target = self.robot.fk(joints_rad)
        ik_solution = self.robot.ik_tcp(t_target)
        self.assertIsNotNone(ik_solution, msg=f"IK failed for sample {joints_rad}")

        t_recovered = self.robot.fk(ik_solution)
        pos_err_mm, ori_err_deg = self._pose_error(t_target, t_recovered)
        self.assertLessEqual(
            pos_err_mm, pos_tol_mm, msg=f"Position error too high: {pos_err_mm:.4f} mm"
        )
        self.assertLessEqual(
            ori_err_deg, ori_tol_deg, msg=f"Orientation error too high: {ori_err_deg:.4f} deg"
        )

    def test_fk_ik_fk_round_trip(self):
        # Use in-limit Arctos samples and verify transform-level round-trip.
        samples_rad = [
            tuple(np.radians([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
            tuple(np.radians([20.0, 15.0, -20.0, 35.0, 10.0, -45.0])),
            tuple(np.radians([-60.0, 40.0, -50.0, -30.0, -20.0, 60.0])),
            tuple(np.radians([90.0, -20.0, 30.0, 80.0, 30.0, 90.0])),
            tuple(np.radians([-120.0, 100.0, -80.0, -120.0, -60.0, -150.0])),
        ]

        for joints_rad in samples_rad:
            with self.subTest(joints_rad=joints_rad):
                self._assert_round_trip(joints_rad, pos_tol_mm=2.0, ori_tol_deg=2.0)

    def test_fk_ik_fk_randomized_samples(self):
        rng = np.random.default_rng(7)
        q_min = np.array(self.robot.min_qlimits, dtype=float)
        q_max = np.array(self.robot.max_qlimits, dtype=float)

        for i in range(50):
            joints_rad = tuple(rng.uniform(q_min, q_max).tolist())
            with self.subTest(random_idx=i, joints_rad=np.round(joints_rad, 3)):
                self._assert_round_trip(joints_rad, pos_tol_mm=3.0, ori_tol_deg=3.0)

    def test_fk_ik_fk_limit_edges(self):
        q_min = np.array(self.robot.min_qlimits, dtype=float)
        q_max = np.array(self.robot.max_qlimits, dtype=float)
        q_mid = 0.5 * (q_min + q_max)

        samples = [tuple(q_mid.tolist())]
        for joint_idx in range(6):
            q_lo = q_mid.copy()
            q_hi = q_mid.copy()
            q_lo[joint_idx] = q_min[joint_idx]
            q_hi[joint_idx] = q_max[joint_idx]
            samples.append(tuple(q_lo.tolist()))
            samples.append(tuple(q_hi.tolist()))

        samples.extend(
            [
                tuple(q_min.tolist()),
                tuple(q_max.tolist()),
                tuple(np.array([q_min[0], q_max[1], q_min[2], q_max[3], q_min[4], q_max[5]]).tolist()),
                tuple(np.array([q_max[0], q_min[1], q_max[2], q_min[3], q_max[4], q_min[5]]).tolist()),
            ]
        )

        for idx, joints_rad in enumerate(samples):
            with self.subTest(edge_idx=idx, joints_rad=np.round(joints_rad, 3)):
                self._assert_round_trip(joints_rad, pos_tol_mm=4.0, ori_tol_deg=4.0)

    def test_unreachable_pose_returns_none(self):
        t_unreachable = np.eye(4)
        t_unreachable[:3, :3] = R.from_euler("xyz", [20.0, -30.0, 45.0], degrees=True).as_matrix()
        t_unreachable[:3, 3] = np.array([5000.0, -4000.0, 3000.0])  # far outside workspace

        ik_solution = self.robot.ik_tcp(t_unreachable)
        self.assertIsNone(ik_solution)


if __name__ == "__main__":
    unittest.main()
