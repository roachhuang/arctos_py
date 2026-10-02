import os
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3

from robot_tools.kinematics import poe
from robot_tools.kinematics import mdh_table as dh
from robot_tools.kinematics.robotarm_class import ArctosArm
from robot_tools.kinematics.tooling import default_flange_to_tcp
from robot_tools.kinematics.urdf_chain import forward_kinematics, geometric_jacobian

T_TOOL = default_flange_to_tcp(poe.TCP_TOOL_LENGTH_MM)
URDF_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "arctos_arm.urdf")
# Joint limits from ros2_ws arctos.urdf.xacro (rad).
Q_LO = np.array([-np.pi, -0.96, -np.pi / 2, -np.pi, -1.55, -np.pi])
Q_HI = np.array([np.pi, 2.18, np.radians(70.0), np.pi, 1.55, np.pi])


def _urdf_tcp(q: np.ndarray) -> np.ndarray:
    return forward_kinematics(poe.URDF_JOINT_ORIGINS_MM, poe.URDF_JOINT_AXES, q, np.zeros(6)) @ T_TOOL


def _rot_err_deg(A: np.ndarray, B: np.ndarray) -> float:
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


class TestPoE(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(0)

    def test_chain_matches_live_urdf_xacro(self) -> None:
        # C_joint axis is 0 -1 0 in the ros2_ws xacro (commit 77d778e).
        np.testing.assert_array_equal(poe.URDF_JOINT_AXES[5], [0.0, -1.0, 0.0])
        arm = ArctosArm(dh.mdh_params)
        np.testing.assert_array_equal(arm.urdf_joint_axes, poe.URDF_JOINT_AXES)
        np.testing.assert_array_equal(arm.urdf_joint_origins_mm, poe.URDF_JOINT_ORIGINS_MM)

    def test_home_pose(self) -> None:
        np.testing.assert_allclose(poe.fk_body(np.zeros(6)), _urdf_tcp(np.zeros(6)), atol=1e-9)

    def test_tcp_between_jaws(self) -> None:
        # Jaws span 28.8..74.5 mm along the flange -y axis; TCP must lie on that segment.
        p = T_TOOL[:3, 3]
        np.testing.assert_allclose(p[[0, 2]], [0.0, 0.0])
        self.assertTrue(-74.5 < p[1] < -28.8)

    def test_fk_body_matches_urdf_chain(self) -> None:
        for _ in range(1000):
            q = self.rng.uniform(Q_LO, Q_HI)
            np.testing.assert_allclose(poe.fk_body(q), _urdf_tcp(q), atol=1e-8)

    def test_body_jacobian_matches_geometric(self) -> None:
        for _ in range(50):
            q = self.rng.uniform(Q_LO, Q_HI)
            Jb = poe.jacobian_body(q)
            # geometric_jacobian(frame="body") is [R^T v_tcp; R^T w], same (v; w) order as PoE
            Jg = geometric_jacobian(
                poe.URDF_JOINT_ORIGINS_MM, poe.URDF_JOINT_AXES, q, np.zeros(6),
                T_flange_to_tcp=T_TOOL, frame="body", point="tcp",
            )
            np.testing.assert_allclose(Jb, Jg, atol=1e-8)

    def test_mdh_model_matches_urdf(self) -> None:
        # Orientation must be exact; position differs only by the official-vs-URDF link lengths.
        for _ in range(1000):
            q = self.rng.uniform(Q_LO, Q_HI)
            flange = dh.flange_pose_in_ros_link6(q)
            T6 = forward_kinematics(poe.URDF_JOINT_ORIGINS_MM, poe.URDF_JOINT_AXES, q, np.zeros(6))
            self.assertLess(_rot_err_deg(flange, T6), 1e-4)
            self.assertLess(np.linalg.norm(flange[:3, 3] - T6[:3, 3]), 8.0)
            tcp_dh = dh.OFFICIAL_BASE_TO_ROS @ dh.mdh_fk(dh.ros_to_official_q(q)) @ dh.DH_TO_URDF_TOOL
            tcp_urdf = T6 @ T_TOOL
            self.assertLess(_rot_err_deg(tcp_dh, tcp_urdf), 1e-4)
            self.assertLess(np.linalg.norm(tcp_dh[:3, 3] - tcp_urdf[:3, 3]), 8.0)


class TestPoECrossCheck(unittest.TestCase):
    """URDF PoE vs MDH PoE vs roboticstoolbox (ERobot from URDF, DHRobot from MDH)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rtb_urdf = rtb.Robot.URDF(URDF_FIXTURE)
        T_tool_m = T_TOOL.copy()
        T_tool_m[:3, 3] /= 1000.0
        cls.rtb_urdf_tool = SE3(T_tool_m, check=False)
        cls.rtb_dh = rtb.DHRobot(dh.mdh_tbl, name="arctos_mdh")
        cls.rtb_dh.tool = SE3(dh.DH_TO_URDF_TOOL, check=False)
        cls.qs = np.random.default_rng(11).uniform(Q_LO, Q_HI, (500, 6))

    def test_fixture_matches_poe_constants(self) -> None:
        joints = [j for j in ET.parse(URDF_FIXTURE).getroot().findall("joint") if j.get("type") == "revolute"]
        xyz = np.array([[float(v) for v in j.find("origin").get("xyz").split()] for j in joints]) * 1000.0
        axes = np.array([[float(v) for v in j.find("axis").get("xyz").split()] for j in joints])
        np.testing.assert_allclose(xyz, poe.URDF_JOINT_ORIGINS_MM, atol=1e-9)
        np.testing.assert_allclose(axes, poe.URDF_JOINT_AXES, atol=0.0)

    def test_urdf_poe_matches_rtb_urdf(self) -> None:
        for q in self.qs:
            T_rtb = self.rtb_urdf.fkine(q, end="tool_link", tool=self.rtb_urdf_tool).A
            T_rtb[:3, 3] *= 1000.0
            np.testing.assert_allclose(poe.fk_body(q, poe.M_TCP_URDF, poe.B_LIST_URDF), T_rtb, atol=1e-8)

    def test_urdf_body_jacobian_matches_rtb_jacobe(self) -> None:
        for q in self.qs[:100]:
            Je = self.rtb_urdf.jacobe(q, end="tool_link", tool=self.rtb_urdf_tool)  # (v [m]; w)
            Jb = poe.jacobian_body(q, poe.B_LIST_URDF)  # (v [mm]; w)
            np.testing.assert_allclose(Jb[3:], Je[3:], atol=1e-9)
            np.testing.assert_allclose(Jb[:3], Je[:3] * 1000.0, atol=1e-8)

    def test_dh_official_poe_matches_rtb_dhrobot(self) -> None:
        for q_ros in self.qs:
            q_off = dh.ros_to_official_q(q_ros)
            T_poe = poe.fk_body(q_off, poe.M_TCP_DH_OFFICIAL, poe.B_LIST_DH_OFFICIAL)
            np.testing.assert_allclose(T_poe, self.rtb_dh.fkine(q_off).A, atol=1e-8)
            np.testing.assert_allclose(T_poe, dh.mdh_fk(q_off) @ dh.DH_TO_URDF_TOOL, atol=1e-8)

    def test_dh_official_body_jacobian_matches_rtb_jacobe(self) -> None:
        for q_ros in self.qs[:100]:
            q_off = dh.ros_to_official_q(q_ros)
            Je = self.rtb_dh.jacobe(q_off)  # (v; w), mm
            Jb = poe.jacobian_body(q_off, poe.B_LIST_DH_OFFICIAL)
            np.testing.assert_allclose(Jb, Je, atol=1e-8)

    def test_dh_ros_poe_is_reparametrised_official_poe(self) -> None:
        for q_ros in self.qs:
            T_off = poe.fk_body(dh.ros_to_official_q(q_ros), poe.M_TCP_DH_OFFICIAL, poe.B_LIST_DH_OFFICIAL)
            T_ros = poe.fk_body(q_ros, poe.M_TCP_DH, poe.B_LIST_DH)
            np.testing.assert_allclose(T_ros, dh.OFFICIAL_BASE_TO_ROS @ T_off, atol=1e-8)

    def test_dh_poe_consistent_with_urdf_poe(self) -> None:
        # Independent derivations: axes/orientation must agree exactly, lengths within a few mm.
        np.testing.assert_allclose(poe.B_LIST_DH[3:], poe.B_LIST_URDF[3:], atol=1e-12)
        np.testing.assert_allclose(poe.M_TCP_DH[:3, :3], poe.M_TCP_URDF[:3, :3], atol=1e-12)
        self.assertLess(np.abs(poe.B_LIST_DH[:3] - poe.B_LIST_URDF[:3]).max(), 2.0)
        self.assertLess(np.linalg.norm(poe.M_TCP_DH[:3, 3] - poe.M_TCP_URDF[:3, 3]), 1.0)
        for q in self.qs:
            T_dh = poe.fk_body(q, poe.M_TCP_DH, poe.B_LIST_DH)
            T_urdf = poe.fk_body(q, poe.M_TCP_URDF, poe.B_LIST_URDF)
            self.assertLess(_rot_err_deg(T_dh, T_urdf), 1e-4)
            self.assertLess(np.linalg.norm(T_dh[:3, 3] - T_urdf[:3, 3]), 8.0)
            Jd, Ju = poe.jacobian_body(q, poe.B_LIST_DH), poe.jacobian_body(q, poe.B_LIST_URDF)
            np.testing.assert_allclose(Jd[3:], Ju[3:], atol=1e-9)


class TestPoEJacobian(unittest.TestCase):
    """PoE-derived Jacobians vs ArctosArm.compute_jacobian / jacob0 and finite differences."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.arm = ArctosArm(dh.mdh_params)
        cls.qs = np.random.default_rng(21).uniform(Q_LO, Q_HI, (300, 6))
        cls.models = {
            "tcp": (poe.M_TCP_URDF, poe.B_LIST_URDF),
            "flange": (poe.M_FLANGE_URDF, poe.B_LIST_FLANGE_URDF),
        }

    def test_geometric_matches_compute_jacobian(self) -> None:
        for point, (M, B) in self.models.items():
            for frame in ("base", "body"):
                for q in self.qs:
                    np.testing.assert_allclose(
                        poe.jacobian_geometric(q, M, B, frame=frame),
                        self.arm.compute_jacobian(q, frame=frame, point=point),
                        atol=1e-8, err_msg=f"{point}/{frame}",
                    )

    def test_geometric_base_tcp_matches_jacob0(self) -> None:
        for q in self.qs:
            np.testing.assert_allclose(poe.jacobian_geometric(q), self.arm.jacob0(q), atol=1e-8)

    def test_body_jacobian_matches_finite_difference(self) -> None:
        # [V_b] = T^-1 dT/dq_i, central differences on fk_body.
        h = 1e-6
        for q in self.qs[:50]:
            T_inv = poe.inv_se3(poe.fk_body(q))
            Jb = poe.jacobian_body(q)
            for i in range(6):
                dq = np.zeros(6)
                dq[i] = h
                dT = (poe.fk_body(q + dq) - poe.fk_body(q - dq)) / (2 * h)
                V = T_inv @ dT
                col = np.array([V[0, 3], V[1, 3], V[2, 3], V[2, 1], V[0, 2], V[1, 0]])
                np.testing.assert_allclose(col, Jb[:, i], atol=1e-5)

    def test_dh_jacobian_consistent_with_compute_jacobian(self) -> None:
        # Angular rows exact; linear rows differ only by the official-vs-URDF link lengths (mm per rad).
        for q in self.qs:
            Jd = poe.jacobian_geometric(q, poe.M_TCP_DH, poe.B_LIST_DH)
            Ja = self.arm.compute_jacobian(q)
            np.testing.assert_allclose(Jd[3:], Ja[3:], atol=1e-9)
            self.assertLess(np.abs(Jd[:3] - Ja[:3]).max(), 10.0)


if __name__ == "__main__":
    unittest.main()
