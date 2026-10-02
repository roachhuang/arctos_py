import unittest
import numpy as np
from robot_tools.kinematics.transforms import TransformationUtils
from robot_tools.kinematics.joint_limits import JointLimits
from robot_tools.kinematics.robotarm_class import ArctosArm
from robot_tools.kinematics.mdh_table import mdh_fk, mdh_params
from robot_tools.kinematics.urdf_chain import forward_kinematics, geometric_jacobian

class TestKinematics(unittest.TestCase):
    def setUp(self):
        self.dh_table = mdh_params
        self.robot = ArctosArm(self.dh_table)

    def test_get_t_0n_matches_mdh_fk(self):
        """get_t_0n must follow the 4-column modified-DH table."""
        q = np.array([0.3, -0.4, 0.5, 0.6, -0.7, 0.8])
        np.testing.assert_allclose(self.robot.get_t_0n(q, 6), mdh_fk(q), atol=1e-9)

    def test_poe_fk_and_jacobian_match_urdf_chain(self):
        """ArctosArm runs on PoE; urdf_chain (per-link transforms) is the independent reference."""
        rng = np.random.default_rng(5)
        self.robot.th_offsets = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
        for q in rng.uniform(-1.5, 1.5, (50, 6)):
            T_f = forward_kinematics(
                self.robot.urdf_joint_origins_mm, self.robot.urdf_joint_axes, q, self.robot.th_offsets
            )
            np.testing.assert_allclose(self.robot.fk_flange(q), T_f, atol=1e-9)
            np.testing.assert_allclose(self.robot.fk(q), T_f @ self.robot.T_flange_to_tcp, atol=1e-9)
            for point in ("tcp", "flange"):
                for frame in ("base", "body"):
                    J_ref = geometric_jacobian(
                        self.robot.urdf_joint_origins_mm, self.robot.urdf_joint_axes, q,
                        self.robot.th_offsets, T_flange_to_tcp=self.robot.T_flange_to_tcp,
                        frame=frame, point=point,
                    )
                    np.testing.assert_allclose(
                        self.robot.compute_jacobian(q, frame=frame, point=point), J_ref, atol=1e-9
                    )

    def test_poe_model_follows_tool_change(self):
        q = np.array([0.3, -0.4, 0.5, 0.6, -0.7, 0.8])
        T_tool = np.eye(4)
        T_tool[:3, 3] = [5.0, -40.0, 12.0]
        self.robot.fk(q)  # populate the cache with the default tool
        self.robot.set_tool_transform(T_tool)
        np.testing.assert_allclose(self.robot.fk(q), self.robot.fk_flange(q) @ T_tool, atol=1e-9)

    def test_joint_limits(self):
        """Test joint limit handling"""
        limits = JointLimits(
            max_limits=(130, 130, 74, 50, 120, 180),
            min_limits=(-130, -78, -66, -30, -90, -180)
        )

        # Test within limits
        angles = [0, 0, 0, 0, 0, 0]
        limited = limits.limit_joint_angles(angles)
        self.assertEqual(angles, limited)

        # Test exceeding limits
        angles = [150, -90, 80, 60, 130, 200]
        limited = limits.limit_joint_angles(angles)
        self.assertEqual(limited, [130, -78, 74, 50, 120, 180])

    def test_transformations(self):
        """Test coordinate transformations"""
        transforms = TransformationUtils()

        # Test pose to transformation matrix
        pose = (100, 200, 300, *np.radians([30, 45, 60]))
        T = transforms.pose2T(pose)

        # Check matrix properties
        self.assertEqual(T.shape, (4, 4))
        self.assertTrue(np.allclose(T[3], [0, 0, 0, 1]))

        # Test transformation matrix to pose
        recovered_pose = transforms.T2Pose(T)
        self.assertEqual(len(recovered_pose), 6)

    def test_forward_kinematics(self):
        """Test TCP forward kinematics calculation"""
        # Test zero configuration
        joint_angles = (0, 0, 0, 0, 0, 0)
        T = self.robot.fk(joint_angles)

        # Check basic properties
        self.assertEqual(T.shape, (4, 4))
        self.assertTrue(np.allclose(T[3], [0, 0, 0, 1]))

        # Test non-zero configuration
        joint_angles = tuple(np.radians([45, 30, -30, 20, 10, 5]))
        T = self.robot.fk(joint_angles)
        self.assertEqual(T.shape, (4, 4))
        self.assertTrue(np.allclose(T[3], [0, 0, 0, 1]))

    def test_inverse_kinematics(self):
        """Test TCP inverse kinematics calculation"""
        # Test with a known configuration
        joint_angles = tuple(np.radians([30, 45, -30, 20, 10, 5]))
        T = self.robot.fk(joint_angles)

        # Calculate IK solution
        ik_solution = self.robot.ik(T)

        # Verify solution exists
        self.assertIsNotNone(ik_solution)
        self.assertEqual(len(ik_solution), 6)

        # Verify forward kinematics of IK solution matches original pose
        T_recovered = self.robot.fk(ik_solution)
        self.assertTrue(np.allclose(T, T_recovered, atol=1e-4))

    def test_explicit_flange_ik_round_trip(self):
        joint_angles = tuple(np.radians([30, 45, -30, 20, 10, 5]))
        T_flange = self.robot.fk_flange(joint_angles)

        ik_solution = self.robot.ik_flange(T_flange)

        self.assertIsNotNone(ik_solution)
        T_recovered = self.robot.fk_flange(ik_solution)
        self.assertTrue(np.allclose(T_flange, T_recovered, atol=1e-4))

    def test_fk_returns_tcp_pose(self):
        q = tuple(np.radians([10, -20, 30, -15, 5, 45]))
        T_tool = np.eye(4)
        T_tool[2, 3] = 75.0
        self.robot.set_tool_transform(T_tool)

        T_tcp = self.robot.fk(q)
        T_expected = self.robot.fk_flange(q) @ T_tool

        self.assertTrue(np.allclose(T_tcp, T_expected, atol=1e-9))

    def test_compute_jacobian_matches_jacob0_by_default(self):
        q = np.radians([10, -20, 30, -15, 5, 45])
        np.testing.assert_allclose(
            self.robot.compute_jacobian(q),
            self.robot.jacob0(q),
            atol=1e-9,
        )

    def test_compute_jacobian_supports_offset_tcp(self):
        q = np.radians([10, -20, 30, -15, 5, 45])
        J_flange = self.robot.compute_jacobian(q, point="flange")

        T_tool = np.eye(4)
        T_tool[2, 3] = 75.0
        self.robot.set_tool_transform(T_tool)
        J_tcp = self.robot.compute_jacobian(q, point="tcp")

        self.assertEqual(J_tcp.shape, (6, self.robot.dof))
        self.assertFalse(np.allclose(J_flange[:3], J_tcp[:3]))
        np.testing.assert_allclose(J_flange[3:], J_tcp[3:], atol=1e-9)

    def test_compute_jacobian_body_frame_is_rotation_of_base_frame(self):
        q = np.radians([10, -20, 30, -15, 5, 45])
        J_base = self.robot.compute_jacobian(q, frame="base", point="tcp")
        J_body = self.robot.compute_jacobian(q, frame="body", point="tcp")
        T_tcp = self.robot.get_flange_pose(q) @ self.robot.T_flange_to_tcp
        R_0tcp = T_tcp[:3, :3]
        adjoint_rotation = np.block([
            [R_0tcp.T, np.zeros((3, 3))],
            [np.zeros((3, 3)), R_0tcp.T],
        ])
        np.testing.assert_allclose(J_body, adjoint_rotation @ J_base, atol=1e-9)

if __name__ == '__main__':
    unittest.main()
