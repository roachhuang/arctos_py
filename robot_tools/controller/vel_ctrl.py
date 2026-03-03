
import numpy as np
def clamp_norm(vec, max_norm):
    n = np.linalg.norm(vec)
    if n > max_norm:
        return vec * (max_norm / (n + 1e-9))
    return vec

def make_twist(error, Kp_pos=0.4, Kp_rot=0.8, v_max=40.0, w_max=0.4):
    # error: [e_p(mm), e_w(rad)]
    V = np.zeros(6)
    V[0:3] = Kp_pos * error[0:3]   # mm/s
    V[3:6] = Kp_rot * error[3:6]   # rad/s
    V[0:3] = clamp_norm(V[0:3], v_max)
    V[3:6] = clamp_norm(V[3:6], w_max)
    return V

def damped_pinv(J, lam=0.05):
    JT = J.T
    return JT @ np.linalg.inv(J @ JT + (lam**2)*np.eye(J.shape[0]))

"""
# Orientation Error (SO(3) log map)This converts a rotation matrix 
R into an axis-angle vector: ϕ=θω^
"""
def rotation_log(R):
    acos_input = (np.trace(R) - 1) / 2.0
    acos_input = np.clip(acos_input, -1, 1)
    theta = np.arccos(acos_input)

    if abs(theta) < 1e-6:
        return np.zeros(3)

    w_hat = (R - R.T) / (2*np.sin(theta))
    return theta * np.array([w_hat[2,1], w_hat[0,2], w_hat[1,0]])

def pose_error(T, Td):
    # position error
    p  = T[0:3, 3]
    pd = Td[0:3, 3]
    e_p = pd - p

    # orientation error
    R  = T[0:3, 0:3]
    Rd = Td[0:3, 0:3]

    R_err = R.T @ Rd
    e_w = rotation_log(R_err)

    return np.concatenate((e_p, e_w))  # [linear; angular]
