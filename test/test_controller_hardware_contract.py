import unittest
import numpy as np

from robot_tools.control.base import BaseController
from robot_tools.models.arctos.hardware_interface import ArctosCanHardwareInterface
from robot_tools.models.arctos.profile import ARCTOS_6DOF_SPEC


class _FakeConn:
    def __init__(self, connect_ok=True, send_ok=True):
        self._connect_ok = connect_ok
        self._send_ok = send_ok
        self.last_cmd = None

    def connect(self) -> bool:
        return self._connect_ok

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
        self.last_cmd = cmd
        return self._send_ok


class TestBaseControllerStateUpdate(unittest.TestCase):
    def test_move_to_angles_updates_state_only_on_success(self):
        dof = ARCTOS_6DOF_SPEC.dof
        conn = _FakeConn(send_ok=True)
        ctrl = BaseController(robot=object(), conn=conn)

        target = tuple([np.radians(10.0)] * dof)
        ctrl.move_to_angles(target)
        self.assertEqual(ctrl.current_angles, target)
        self.assertIsNotNone(conn.last_cmd)
        self.assertTrue(
            np.allclose(conn.last_cmd["joint_angle"], [10.0] * dof, atol=1e-9)
        )

    def test_move_to_angles_does_not_update_state_on_send_failure(self):
        dof = ARCTOS_6DOF_SPEC.dof
        conn = _FakeConn(send_ok=False)
        ctrl = BaseController(robot=object(), conn=conn)
        initial = ctrl.current_angles

        target = tuple([np.radians(15.0)] * dof)
        ctrl.move_to_angles(target)
        self.assertEqual(ctrl.current_angles, initial)
        self.assertIsNotNone(conn.last_cmd)


class TestArctosHardwareSendValidation(unittest.TestCase):
    def test_send2arduino_rejects_when_disconnected(self):
        hw = ArctosCanHardwareInterface()
        hw._connected = False
        ok = hw.send2Arduino({"joint_angle": [0.0] * ARCTOS_6DOF_SPEC.dof, "ack": True})
        self.assertFalse(ok)

    def test_send2arduino_rejects_invalid_shape(self):
        hw = ArctosCanHardwareInterface()
        hw._connected = True
        ok = hw.send2Arduino({"joint_angle": [0.0] * (ARCTOS_6DOF_SPEC.dof - 1), "ack": True})
        self.assertFalse(ok)

    def test_send2arduino_rejects_nonfinite_payload(self):
        hw = ArctosCanHardwareInterface()
        hw._connected = True
        angles = [0.0] * ARCTOS_6DOF_SPEC.dof
        angles[2] = np.nan
        ok = hw.send2Arduino({"joint_angle": angles, "ack": True})
        self.assertFalse(ok)

    def test_send2arduino_rejects_when_wrist_zero_unavailable(self):
        hw = ArctosCanHardwareInterface()
        hw._connected = True
        hw._wrist_zero_set = False
        hw._initialize_wrist_zero = lambda: None
        hw._run_position = lambda can_id, target_counts, rpm, accel_cmd, ack=True: True
        ok = hw.send2Arduino({"joint_angle": [0.0] * ARCTOS_6DOF_SPEC.dof, "ack": True})
        self.assertFalse(ok)

    def test_send2arduino_accepts_valid_command_with_wrist_zero(self):
        hw = ArctosCanHardwareInterface()
        hw._connected = True
        hw._wrist_zero_set = True
        hw._m5_zero_counts = 0
        hw._m6_zero_counts = 0
        hw._run_position = lambda can_id, target_counts, rpm, accel_cmd, ack=True: True
        hw._last_sent_counts[4] = -(2**31)
        hw._last_sent_counts[5] = -(2**31)
        ok = hw.send2Arduino({"joint_angle": [0.0] * ARCTOS_6DOF_SPEC.dof, "ack": True})
        self.assertTrue(ok)

    def test_axis_command_rpm_scales_with_gear_ratio(self):
        hw = ArctosCanHardwareInterface(joint_velocity_default_deg_s=30.0)
        j1_rpm = hw._axes[0].command_rpm
        j2_rpm = hw._axes[1].command_rpm
        self.assertGreater(j2_rpm, j1_rpm)

    def test_b_axis_sign_is_inverted_by_profile(self):
        hw = ArctosCanHardwareInterface()
        b_axis = hw._axes[4]
        self.assertLess(b_axis.joint_to_motor_sign, 0.0)
        self.assertLess(b_axis.deg_to_counts, 0.0)


if __name__ == "__main__":
    unittest.main()
