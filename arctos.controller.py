import can
import struct
import time
import numpy as np

# -------------------------
# CAN BUS
# -------------------------

bus = can.interface.Bus(channel='can0', bustype='socketcan')

def send_joint_position(joint_id, angle):
    data = struct.pack("<f", angle)

    msg = can.Message(
        arbitration_id=joint_id,
        data=data,
        is_extended_id=False
    )

    bus.send(msg)

# -------------------------
# GCODE PARSER
# -------------------------

def parse_gcode(line):

    cmd = {}

    for token in line.split():

        if token.startswith("X"):
            cmd["x"] = float(token[1:])

        if token.startswith("Y"):
            cmd["y"] = float(token[1:])

        if token.startswith("Z"):
            cmd["z"] = float(token[1:])

        if token.startswith("F"):
            cmd["feed"] = float(token[1:])

    return cmd

# -------------------------
# IK PLACEHOLDER
# -------------------------

def ik_solver(x,y,z):

    # replace with your real IK
    q = np.array([
        x*0.01,
        y*0.01,
        z*0.01,
        0,
        0,
        0
    ])

    return q

# -------------------------
# TRAJECTORY INTERPOLATION
# -------------------------

def interpolate(q_start, q_end, steps=50):

    traj = []

    for i in range(steps):

        alpha = i/(steps-1)

        q = (1-alpha)*q_start + alpha*q_end

        traj.append(q)

    return traj

# -------------------------
# EXECUTE TRAJECTORY
# -------------------------

def send_trajectory(traj):

    for q in traj:

        for j,angle in enumerate(q):

            send_joint_position(j+1,angle)

        time.sleep(0.01)

# -------------------------
# MAIN LOOP
# -------------------------

current_q = np.zeros(6)

with open("test.gcode") as f:

    for line in f:

        if line.startswith(("G0","G1")):

            cmd = parse_gcode(line)

            if "x" in cmd:

                target_q = ik_solver(
                    cmd.get("x",0),
                    cmd.get("y",0),
                    cmd.get("z",0)
                )

                traj = interpolate(current_q,target_q)

                send_trajectory(traj)

                current_q = target_q