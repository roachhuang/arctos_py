import unittest

import numpy as np

from robot_tools.analysis import compute_pca, jacobian_manipulability
from robot_tools.perception import compute_approach_pose
from robot_tools.tasks import (
    make_pose,
    offset_along_tool_axis,
    plan_pick_and_place_transforms,
)
from robot_tools.planning.joint_paths import generate_joint_path


class TestTaskAndAnalysisUtils(unittest.TestCase):
    def test_offset_along_tool_axis_uses_local_frame(self):
        pose = make_pose([10, 20, 30], [0, 90, 0])
        shifted = offset_along_tool_axis(pose, 25, axis="z")
        np.testing.assert_allclose(shifted[:3, 3], np.array([35.0, 20.0, 30.0]), atol=1e-9)

    def test_plan_pick_and_place_transforms_returns_standard_waypoints(self):
        object_pose = np.eye(4)
        place_pose = np.eye(4)
        place_pose[0, 3] = 100.0
        tool_offset = make_pose([0, 0, 50], [0, 0, 0])

        waypoints = plan_pick_and_place_transforms(
            object_pose,
            place_pose,
            tool_offset_pose=tool_offset,
            approach_distance=25.0,
            retreat_distance=10.0,
        )

        self.assertEqual(
            list(waypoints.keys()),
            ["approach", "grasp", "retreat", "pre_place", "place", "post_place"],
        )
        np.testing.assert_allclose(waypoints["grasp"][:3, 3], np.array([0.0, 0.0, 50.0]))
        np.testing.assert_allclose(waypoints["place"][:3, 3], np.array([100.0, 0.0, 50.0]))

    def test_compute_approach_pose_aligns_tcp_z_against_approach_vector(self):
        target = np.eye(4)
        pose = compute_approach_pose(target, np.array([0.0, 0.0, 1.0]), offset=40.0)
        np.testing.assert_allclose(pose[:3, 3], np.array([0.0, 0.0, 40.0]))
        np.testing.assert_allclose(pose[:3, 2], np.array([0.0, 0.0, -1.0]))

    def test_compute_pca_returns_sorted_principal_axes(self):
        points = np.array(
            [
                [-2.0, 0.0, 0.0],
                [-1.0, 0.1, 0.0],
                [1.0, -0.1, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 0.05],
            ]
        )
        result = compute_pca(points)

        self.assertIn("centroid", result)
        self.assertIn("eigenvalues", result)
        self.assertGreaterEqual(result["eigenvalues"][0], result["eigenvalues"][1])
        self.assertGreaterEqual(result["eigenvalues"][1], result["eigenvalues"][2])
        self.assertEqual(result["longest dimension"].shape, (3,))

    def test_jacobian_manipulability_reports_identity_metrics(self):
        min_singular, max_singular, manipulability, weakest_direction = jacobian_manipulability(np.eye(3))
        self.assertEqual(min_singular, 1.0)
        self.assertEqual(max_singular, 1.0)
        self.assertEqual(manipulability, 1.0)
        self.assertEqual(weakest_direction.shape, (3,))

    def test_generate_joint_path_respects_endpoints(self):
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, -2.0, 0.5])
        path = generate_joint_path(start, end, max_step_size=0.5)
        np.testing.assert_allclose(path[0], start)
        np.testing.assert_allclose(path[-1], end)
        self.assertGreaterEqual(len(path), 6)


if __name__ == "__main__":
    unittest.main()
