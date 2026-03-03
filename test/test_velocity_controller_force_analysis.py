import unittest
import numpy as np

from robot_tools.controller.velocity_controller import VelocityController
from robot_tools.arctos.profile import ARCTOS_6DOF_SPEC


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


if __name__ == "__main__":
    unittest.main()
