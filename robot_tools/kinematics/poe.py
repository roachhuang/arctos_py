"""Body-frame product-of-exponentials (PoE) kinematics for the Arctos arm.

Forward kinematics:

    T_sb(q) = M @ exp([B_1] q_1) @ ... @ exp([B_6] q_6)

M is the home pose (q = 0) of the end-effector frame {b} in the base frame {s}. Screw axes
B_i are expressed in {b}, by default the 65 mm gripper-center TCP. Twists and screws are
ordered (v, omega), as in ROS geometry_msgs/Twist; lengths in mm, angles in rad.

Public API:
  * Lie-group helpers: skew, adjoint, inv_se3, exp_twist.
  * Model builders: space_screws_from_urdf / home_pose_from_urdf / body_screws (URDF) and
    mdh_home_frames / space_screws_from_mdh / home_pose_from_mdh (MDH).
  * fk_body(q, M, B_list): 4x4 pose of {b} in {s}.
  * jacobian_body: screw-theory body Jacobian, rows (v; omega), in {b}.
  * jacobian_geometric(q, M, B_list, frame): velocity of the {b} origin, rows (v; omega), in base axes
    (frame="base", = RTB jacob0) or TCP axes (frame="body"). Used by ArctosArm.compute_jacobian.
  Joint inputs are the PoE joint variables; ArctosArm adds its th_offsets before calling.

Three models are provided (module constants, each an (M, S_list, B_list) triple):

  * URDF  (M_TCP_URDF, B_LIST_URDF): from the ros2_ws arctos_description xacro chain.
    SOURCE OF TRUTH: used by ArctosArm at runtime and shared with ROS/MoveIt. The unsuffixed
    M_TCP / S_LIST / B_LIST are aliases of this model.
  * MDH   (M_TCP_DH,   B_LIST_DH):   SANITY CHECK ONLY. From the official modified-DH table (mdh_table),
    re-expressed in the ROS base frame and ROS joint variables with the same TCP, so
    both models take the same q and return the same frame (they differ only by the
    official-vs-URDF link lengths, a few mm).
  * MDH native (M_TCP_DH_OFFICIAL, B_LIST_DH_OFFICIAL): official base frame and
    official joint angles, directly comparable with roboticstoolbox DHRobot(mdh_tbl).
  * Flange variant (M_FLANGE_URDF, B_LIST_FLANGE_URDF): URDF model with {b} at the flange,
    for point="flange" Jacobians.

URDF derivation (all URDF joint origins have zero rpy, so at q = 0 every joint frame is
parallel to the base frame {s}):
  * omega_i = URDF axis_i                   (unit rotation axis, in {s})
  * p_i     = sum(origins[0..i])            (point on axis i, in {s}, mm)
  * S_i     = (-omega_i x p_i, omega_i)      space screw axis
  * M       = Trans(p_6) @ T_flange_to_tcp   home pose of the TCP
  * B_i     = Ad_{M^-1} S_i                  body screw axis
              v_b = R^T (v_i + omega_i x p_M),  omega_b = R^T omega_i

MDH derivation (frames from the Craig link transforms at the home configuration):
  * T_0i    = prod_k mdh_transform(alpha_k, a_k, d_k, q_home_k + offset_k)
  * omega_i = sign_i * z-axis of T_0i,  p_i = origin of T_0i
  * S_i     = (-omega_i x p_i, omega_i),  M = T_base @ T_06(q_home) @ T_flange_to_tcp
    with q_official = sign * q + q_home, so the PoE variable q is the ROS joint angle.
"""

import numpy as np
from numpy import ndarray

from . import mdh_table as dh
from .tooling import default_flange_to_tcp

# Exact 6R chain from ros2_ws arctos_description/urdf/arctos.urdf.xacro (same as ArctosArm).
URDF_JOINT_ORIGINS_MM = np.array(
    [
        [0.0, 0.0, 112.6],        # X_joint
        [0.0, -20.356, 175.0],    # Y_joint
        [0.0, 1.365, 261.035],    # Z_joint
        [0.0, -138.81, 21.7651],  # A_joint
        [0.0, -125.43, -1.84],    # B_joint
        [0.0, -39.8, 0.0],        # C_joint
    ],
    dtype=float,
)
URDF_JOINT_AXES = np.array(
    [
        [0.0, 0.0, 1.0],   # X_joint
        [1.0, 0.0, 0.0],   # Y_joint
        [1.0, 0.0, 0.0],   # Z_joint
        [0.0, 1.0, 0.0],   # A_joint
        [-1.0, 0.0, 0.0],  # B_joint
        [0.0, -1.0, 0.0],  # C_joint
    ],
    dtype=float,
)
TCP_TOOL_LENGTH_MM = 65.0


def skew(w: ndarray) -> ndarray:
    """3-vector -> so(3) matrix."""
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def adjoint(T: ndarray) -> ndarray:
    """6x6 adjoint of an SE(3) transform, for (v, omega) twists."""
    R, p = T[:3, :3], T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[3:, 3:] = R
    Ad[:3, 3:] = skew(p) @ R
    return Ad


def inv_se3(T: ndarray) -> ndarray:
    """Inverse of an SE(3) transform: [R^T, -R^T p]."""
    R, p = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ p
    return Ti


def exp_twist(screw: ndarray, theta: float) -> ndarray:
    """exp([S] theta) for a revolute unit screw S = (v, omega), |omega| = 1."""
    v, w = screw[:3], screw[3:]
    W = skew(w)
    W2 = W @ W
    s, c = np.sin(theta), np.cos(theta)
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + s * W + (1.0 - c) * W2
    T[:3, 3] = (theta * np.eye(3) + (1.0 - c) * W + (theta - s) * W2) @ v
    return T


def space_screws_from_urdf(origins_mm: ndarray, axes: ndarray) -> ndarray:
    """6xn space screw axes (columns) for a URDF chain whose joint origins have zero rpy."""
    p = np.cumsum(origins_mm, axis=0)
    w = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    return np.vstack([np.cross(-w, p).T, w.T])


def home_pose_from_urdf(origins_mm: ndarray, T_flange_to_ee: ndarray) -> ndarray:
    """End-effector pose at q = 0: flange at the last joint origin, then the tool transform."""
    T_flange = np.eye(4)
    T_flange[:3, 3] = origins_mm.sum(axis=0)
    return T_flange @ T_flange_to_ee


def body_screws(S_list: ndarray, M: ndarray) -> ndarray:
    """B = Ad_{M^-1} S, column-wise."""
    return adjoint(inv_se3(M)) @ S_list


def mdh_home_frames(mdh_params: ndarray, q_home: ndarray) -> list[ndarray]:
    """T_0i (i = 1..n) at the home configuration; mdh_params rows are [alpha, a, d, offset]."""
    frames = []
    T = np.eye(4)
    for (alpha, a, d, offset), q in zip(mdh_params, q_home):
        T = T @ dh.mdh_transform(alpha, a, d, q + offset)
        frames.append(T.copy())
    return frames


def space_screws_from_mdh(
    mdh_params: ndarray, q_home: ndarray, signs: ndarray, T_base: ndarray = np.eye(4)
) -> ndarray:
    """6xn space screw axes in the frame T_base @ {official base}, for q = (q_off - q_home) / sign."""
    S = np.zeros((6, len(mdh_params)))
    for i, (T, s) in enumerate(zip(mdh_home_frames(mdh_params, q_home), signs)):
        Ts = T_base @ T
        w = s * Ts[:3, 2]
        S[:3, i] = -np.cross(w, Ts[:3, 3])
        S[3:, i] = w
    return S


def home_pose_from_mdh(
    mdh_params: ndarray, q_home: ndarray, T_flange_to_ee: ndarray, T_base: ndarray = np.eye(4)
) -> ndarray:
    """End-effector pose at the home configuration."""
    return T_base @ mdh_home_frames(mdh_params, q_home)[-1] @ T_flange_to_ee


# URDF model (runtime default, same chain as ArctosArm).
M_TCP_URDF = home_pose_from_urdf(URDF_JOINT_ORIGINS_MM, default_flange_to_tcp(TCP_TOOL_LENGTH_MM))
S_LIST_URDF = space_screws_from_urdf(URDF_JOINT_ORIGINS_MM, URDF_JOINT_AXES)
B_LIST_URDF = body_screws(S_LIST_URDF, M_TCP_URDF)

# MDH model in the ROS base frame / ROS joint variables, same TCP as the URDF model.
M_TCP_DH = home_pose_from_mdh(
    dh.mdh_params, dh.ROS_TO_OFFICIAL_OFFSET_RAD, dh.DH_TO_URDF_TOOL, dh.OFFICIAL_BASE_TO_ROS
)
S_LIST_DH = space_screws_from_mdh(
    dh.mdh_params, dh.ROS_TO_OFFICIAL_OFFSET_RAD, dh.ROS_TO_OFFICIAL_SIGN, dh.OFFICIAL_BASE_TO_ROS
)
B_LIST_DH = body_screws(S_LIST_DH, M_TCP_DH)

# MDH model in the official base frame / official joint angles (as roboticstoolbox DHRobot).
M_TCP_DH_OFFICIAL = home_pose_from_mdh(dh.mdh_params, np.zeros(6), dh.DH_TO_URDF_TOOL)
S_LIST_DH_OFFICIAL = space_screws_from_mdh(dh.mdh_params, np.zeros(6), np.ones(6))
B_LIST_DH_OFFICIAL = body_screws(S_LIST_DH_OFFICIAL, M_TCP_DH_OFFICIAL)

# URDF model with {b} at the flange (Link_6_1 / tool_link), for point="flange" Jacobians.
M_FLANGE_URDF = home_pose_from_urdf(URDF_JOINT_ORIGINS_MM, np.eye(4))
B_LIST_FLANGE_URDF = body_screws(S_LIST_URDF, M_FLANGE_URDF)

# Backward-compatible names: the URDF model.
M_TCP, S_LIST, B_LIST = M_TCP_URDF, S_LIST_URDF, B_LIST_URDF


def fk_body(q_rad: ndarray, M: ndarray = M_TCP, B_list: ndarray = B_LIST) -> ndarray:
    """T_sb = M exp([B1]q1) ... exp([Bn]qn); base-frame TCP pose in mm."""
    T = np.array(M, dtype=float)
    for B, q in zip(B_list.T, np.asarray(q_rad, dtype=float)):
        T = T @ exp_twist(B, q)
    return T


def jacobian_body(q_rad: ndarray, B_list: ndarray = B_LIST) -> ndarray:
    """6xn body Jacobian, rows (v; omega), expressed in the TCP frame {b}.

    J_i = Ad_{(e^{B_{i+1}q_{i+1}}...e^{B_n q_n})^-1} B_i.
    v is the velocity of the TCP origin and omega the angular velocity, both in {b} axes.
    """
    q = np.asarray(q_rad, dtype=float)
    n = B_list.shape[1]
    J = np.zeros((6, n))
    J[:, n - 1] = B_list[:, n - 1]
    T = np.eye(4)
    for i in range(n - 2, -1, -1):
        T = T @ exp_twist(-B_list[:, i + 1], q[i + 1])
        J[:, i] = adjoint(T) @ B_list[:, i]
    return J


def jacobian_geometric(
    q_rad: ndarray, M: ndarray = M_TCP, B_list: ndarray = B_LIST, *, frame: str = "base"
) -> ndarray:
    """6xn geometric Jacobian, rows (v; omega), of the {b} origin.

    Same layout as urdf_chain.geometric_jacobian and ROS twists; frame="base" matches RTB jacob0 and
    frame="body" matches RTB jacobe.

    frame="body": (v_b; omega_b), identical to jacobian_body, in TCP axes.
    frame="base": (R v_b; R omega_b), R = rotation of {b} in {s}. This is the TCP origin
        velocity and angular velocity rotated into base axes.

    Raises:
        ValueError: if frame is not "base" or "body".
    """
    if frame not in {"base", "body"}:
        raise ValueError("frame must be 'base' or 'body'")
    Jb = jacobian_body(q_rad, B_list)
    if frame == "body":
        return Jb
    R = fk_body(q_rad, M, B_list)[:3, :3]
    return np.vstack([R @ Jb[:3], R @ Jb[3:]])
