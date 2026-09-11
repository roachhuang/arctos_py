import unittest
import numpy as np

from robot_tools.control.velocity import VelocityController
from robot_tools.models.arctos.profile import ARCTOS_6DOF_SPEC


class _FakeConn:
    def connect(self) -> bool:
        return True

    def disconnect(self) -> None:
        return None

    def enable(self) -> None:
        return None

    def disable(self) -> None:
        return None

    def calibrate(self) -> None:
        return None

    def grab(self) -> None:
        return None

    def drop(self) -> None:
        return None

    def send2Arduino(self, cmd: dict) -> bool:
        return True


class _RobotWithComputeJacobian:
    def compute_jacobian(self, q):
        return np.eye(ARCTOS_6DOF_SPEC.dof)


class _RobotWithJacob0:
    def jacob0(self, q):
        return np.eye(ARCTOS_6DOF_SPEC.dof)

    def fk(self, q):
        T = np.eye(4, dtype=float)
        T[:3, :3] = np.array(
            [
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        return T


class _RobotWithoutJacobian:
    pass


class TestVelocityControllerForceAnalysis(unittest.TestCase):
    def test_force_analysis_uses_compute_jacobian_when_available(self):
        ctrl = VelocityController(robot=_RobotWithComputeJacobian(), conn=_FakeConn())
        desired_force = np.array([1.0, 2.0, 3.0, 0.1, 0.2, 0.3], dtype=float)
        q = np.zeros(ARCTOS_6DOF_SPEC.dof, dtype=float)

        result = ctrl.force_analysis(desired_force, q)

        np.testing.assert_allclose(result["joint_torques"], desired_force)
        np.testing.assert_allclose(result["force_difficulty"], np.ones(ARCTOS_6DOF_SPEC.dof))
        self.assertEqual(result["hardest_force_direction"].shape[0], ARCTOS_6DOF_SPEC.dof)

    def test_force_analysis_falls_back_to_jacob0(self):
        ctrl = VelocityController(robot=_RobotWithJacob0(), conn=_FakeConn())
        desired_force = np.array([0.5, 0.0, -0.5, 0.2, -0.2, 0.1], dtype=float)
        q = np.zeros(ARCTOS_6DOF_SPEC.dof, dtype=float)

        result = ctrl.force_analysis(desired_force, q)

        np.testing.assert_allclose(result["joint_torques"], desired_force)
        np.testing.assert_allclose(result["force_difficulty"], np.ones(ARCTOS_6DOF_SPEC.dof))
        self.assertEqual(result["hardest_force_direction"].shape[0], ARCTOS_6DOF_SPEC.dof)

    def test_force_analysis_raises_when_no_jacobian_api(self):
        ctrl = VelocityController(robot=_RobotWithoutJacobian(), conn=_FakeConn())
        desired_force = np.ones(ARCTOS_6DOF_SPEC.dof, dtype=float)
        q = np.zeros(ARCTOS_6DOF_SPEC.dof, dtype=float)

        with self.assertRaises(AttributeError):
            ctrl.force_analysis(desired_force, q)

    def test_apply_singularity_avoidance_reduces_cartesian_speed_near_singularity(self):
        ctrl = VelocityController(robot=_RobotWithJacob0(), conn=_FakeConn())
        ctrl.manipulability_threshold = 0.1
        J = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 0.001])
        x_dot = np.ones(6, dtype=float)

        x_eff, w, lambda_sq = ctrl._apply_singularity_avoidance(
            J_eff=J,
            x_eff=x_dot,
            strict_circle_mode=False,
        )

        self.assertLess(np.linalg.norm(x_eff), np.linalg.norm(x_dot))
        self.assertGreater(np.linalg.norm(x_eff), 0.0)
        self.assertGreater(w, 0.0)
        self.assertGreaterEqual(lambda_sq, 1e-4)

    def test_canonical_twist_frame_accepts_space_and_body_aliases(self):
        self.assertEqual(VelocityController._canonical_twist_frame("space"), "base")
        self.assertEqual(VelocityController._canonical_twist_frame("world"), "base")
        self.assertEqual(VelocityController._canonical_twist_frame("body"), "tool")
        self.assertEqual(VelocityController._canonical_twist_frame("tcp"), "tool")

    def test_twist_to_base_rotates_body_twist(self):
        ctrl = VelocityController(robot=_RobotWithJacob0(), conn=_FakeConn())
        q = np.zeros(ARCTOS_6DOF_SPEC.dof, dtype=float)
        body_twist = np.array([10.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=float)

        base_twist = ctrl._twist_to_base(body_twist, q, frame="body")

        np.testing.assert_allclose(base_twist[:3], [0.0, 10.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(base_twist[3:], [0.0, 1.0, 0.0], atol=1e-9)

    def test_space_and_body_twist_ctrl_delegate_to_cartesian_velocity_loop(self):
        ctrl = VelocityController(robot=_RobotWithJacob0(), conn=_FakeConn())
        calls = []

        def _fake_cartesian_space_vel_ctrl(*, x_dot_func, duration, frame, **kwargs):
            calls.append((x_dot_func, duration, frame, kwargs))
            return frame

        ctrl.cartesian_space_vel_ctrl = _fake_cartesian_space_vel_ctrl

        result_space = ctrl.space_twist_ctrl(lambda t: np.zeros(6), duration=1.0, command_ack=False)
        result_body = ctrl.body_twist_ctrl(lambda t: np.zeros(6), duration=2.0, command_ack=True)

        self.assertEqual(result_space, "space")
        self.assertEqual(result_body, "body")
        self.assertEqual(calls[0][1], 1.0)
        self.assertEqual(calls[0][2], "space")
        self.assertEqual(calls[0][3]["command_ack"], False)
        self.assertEqual(calls[1][1], 2.0)
        self.assertEqual(calls[1][2], "body")
        self.assertEqual(calls[1][3]["command_ack"], True)


if __name__ == "__main__":
    unittest.main()
