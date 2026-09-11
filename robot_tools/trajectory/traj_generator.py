import numpy as np

def quintic_time_scaling(t, T):
    """_summary_

    Args:
        t (_type_): _description_
        T (_type_): _description_

    Returns:
        _type_: _description_
        θ(t), θ˙(t), θ¨(t)
    """
    tau = t / T
    s = 10*tau**3 - 15*tau**4 + 6*tau**5
    s_dot = (30*tau**2 - 60*tau**3 + 30*tau**4) / T
    s_ddot = (60*tau - 180*tau**2 + 120*tau**3) / (T**2)
    return s, s_dot, s_ddot


def generate_trajectory(theta_start, theta_goal, T, dt):
    """
    θ(s)=θstart+s(θgoal−θstart)
    s(t)=10τ3−15τ4+6τ5, τ=t/T
    Then compute:
        s˙(t)
        s¨(t)
    and plug into:
        θ˙=(θgoal−θstart)⋅s˙
        θ¨=(θgoal−θstart)⋅s¨ 
    outputs:
        joint positions  
        velocities 
        timestamps 
    """
    theta_start = np.array(theta_start)
    theta_goal = np.array(theta_goal)

    t_values = np.arange(0, T+dt, dt)

    theta_traj = []
    theta_dot_traj = []
    theta_ddot_traj = []

    delta = theta_goal - theta_start

    for t in t_values:
        s, s_dot, s_ddot = quintic_time_scaling(t, T)

        theta = theta_start + s * delta
        theta_dot = delta * s_dot
        theta_ddot = delta * s_ddot

        theta_traj.append(theta)
        theta_dot_traj.append(theta_dot)
        theta_ddot_traj.append(theta_ddot)

    return t_values, np.array(theta_traj), np.array(theta_dot_traj), np.array(theta_ddot_traj)

    """
    4. How to use this in YOUR system
Option A — Arduino (stepper control)

Send:

position trajectory → convert to steps
use your buffer queue

👉 BEST approach:

send small increments at fixed dt
don't send full trajectory at once
Option B — ROS2 controller

Publish:

/joint_trajectory

or use:

JointTrajectoryPoint:
  positions
  velocities
  time_from_start
    5. Critical tuning (this matters)
    (1) Choose T carefully
    Too small:
    high velocity → missed steps
    Too large:
    slow robot
        max(theta_dot) < motor limit
    dt must match control loop
    Arduino: ~10–20 ms
    ROS2: 100 Hz typical
    (3) Stepper-specific advice (important)

Steppers hate:

sudden acceleration

Quintic scaling fixes:

zero velocity at start/end
zero acceleration at start/end

👉 This is why we use it (not cubic)
    example:
        theta_start = [0, 0, 0, 0, 0, 0]
        theta_goal  = [1.0, -0.5, 0.8, 0.3, -1.2, 0.6]
        T = 5.0     # seconds
        dt = 0.01   # control loop (100 Hz)
        t, theta, theta_dot, theta_ddot = generate_trajectory(
        theta_start, theta_goal, T, dt
        )
    """