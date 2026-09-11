# Small Robot Arm

This project implements a 6-DOF (Degrees of Freedom) robotic arm with advanced control capabilities, including forward/inverse kinematics, trajectory planning, and velocity-based control.

## Features

- **Forward and Inverse Kinematics**: Based on Denavit-Hartenberg parameters
- **Trajectory Planning**: Linear functions with parabolic blends
- **Velocity-Based Control**: Jacobian-based velocity control for smooth motion
- **Multiple Motion Patterns**:
  - Circular motion
  - Figure-eight patterns
  - Square paths with rounded corners
  - Spiral trajectories
  - Zigzag patterns
- **3D Camera Integration**: Object detection and pick-and-place operations
- **Graceful Shutdown**: Signal handling for clean program termination
- **Real-time Visualization**: 3D plotting of robot movement

## Installation
pip freeze > requirements.txt 記錄當前專案的所有套件版本
### Prerequisites

- Python 3.6 or higher
- Arduino IDE (for firmware upload)
- USB connection to Arduino

### System Dependencies (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install python3-venv python3-dev
```

### Setup Virtual Environment

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/smallRobotArm.git
   cd smallRobotArm
   ```

2. Create a virtual environment:
   ```bash
   python3 -m venv myenv
   source myenv/bin/activate  # Linux/macOS
   ```

3. Install Python dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### Required Libraries

The project depends on the following Python packages:

- **numpy** (>=1.17.3, <2.0.0): For numerical computations
- **scipy** (>=1.6): For scientific computing
- **pyserial** (>=3.5): For serial communication with Arduino
- **spatialmath-python** (>=1.1.14): For spatial mathematics and transformations
- **pandas** (>=1.2.4): For data manipulation
- **matplotlib** (>=3.3.4): For plotting and visualization
- **roboticstoolbox-python** (==1.1.1): For robotics algorithms

### Arduino Setup

1. Connect the Arduino to your computer via USB
2. Upload the firmware from the `firmware` directory using Arduino IDE
3. Note the serial port (e.g., `/dev/ttyUSB0` or `COM3`)

### Verify Installation

Test the installation by running:
```bash
python -c "import roboticstoolbox as rtb; print(rtb.__version__)"
```

## Usage

### Basic Control

Run the main control script:
```bash
python small_robot_arm.py
```

For UI control:
```bash
python ui_for_smallrobotarm1.py
```

### Velocity Control

Run the Jacobian-based velocity control demo:
```bash
python jacobian_vel_ctrl.py
```

This demonstrates various motion patterns including:
- Constant velocity motion
- Circular paths
- Figure-eight patterns
- Square paths with rounded corners

### Pick and Place

For object detection and manipulation:
```bash
python pick_n_place.py
```

## Project Structure

- `robot_tools/`: Core functionality modules
  - `kinematics/`: Forward and inverse kinematics
  - `control/`: Robot motion control
  - `serial/`: Communication with Arduino
  - `trajectory/`: Path planning and interpolation
  - `misc/`: Helper functions and utilities
- `examples/`: Example scripts demonstrating specific features
- `test/`: Test scripts and utilities
- `firmware/`: Arduino firmware for motor control

## Implementation Details

1. **Kinematics**: Uses standard DH parameters for a 6-DOF arm
2. **Control System**: Implements both joint-space and task-space control
3. **Communication**: Serial protocol for Arduino communication with acknowledgment system
4. **Motion Planning**: Linear functions with parabolic blends for smooth acceleration/deceleration

## Advanced Features

### Velocity Control

The system implements Jacobian-based velocity control:

```python
controller.velocity_control(
    robot=robot_model,
    q_init=initial_joint_angles,
    x_dot_func=lambda t: velocity_function(t),
    dt=0.05,
    duration=10.0
)
```

### Approach Pose Calculation

For object manipulation, the system can calculate approach poses:

```python
T_approach = controller.compute_approach_pose(
    T_object,
    approach_vector,
    offset=50  # mm
)
```

## References

- [Original YouTube Tutorial](https://www.youtube.com/watch?v=oFCUw1pXlnA)
- [Robotics Toolbox Documentation](https://petercorke.github.io/robotics-toolbox-python/)
- [Coursera Robotics Course](https://www.coursera.org/learn/robotics1/lecture/EddnO/7-3-gui-ji-gui-hua-shi-li-fang-fa-er)

## Future Development

- G-code interpreter for standard CNC-style commands
- Improved trajectory planning with obstacle avoidance
- Enhanced 3D vision system for object recognition
- Web-based control interface

## Arctos Porting (WIP)

This repository now includes an Arctos profile scaffold:

- `robot_tools/arctos/profile.py`: Arctos 6-DOF axis naming, CAN IDs, gear ratios, and default joint limits
- `robot_tools/arctos/conversion.py`: joint-degree <-> motor-step conversion helpers
- `robot_tools/arctos/mks_servo_driver.py`: Python SocketCAN port of `mks_servo_driver.cpp/.hpp`
- `robot_tools/arctos/hardware_interface.py`: controller-level CAN adapter used by `BaseController`

Quick check:

```python
from robot_tools.models.arctos import ARCTOS_6DOF_SPEC, axis_degrees_to_steps

# joint_1 / axis X
x_axis = ARCTOS_6DOF_SPEC.axes[0]
steps = axis_degrees_to_steps(90.0, x_axis)
print(steps)
```

Recommended migration order:

1. Replace small arm DH constants in `robot_tools/kinematics/std_dh_table.py` with Arctos geometry.
2. Move hardcoded limits/rest poses from `robot_tools/kinematics/robotarm_class.py` and `robot_tools/control/base.py` to a selected robot profile.
3. Swap Arduino serial protocol (`robot_tools/serial/serial_class.py`) for your Arctos hardware transport (CAN/driver stack).

### CAN runtime

`BaseController` now uses CAN by default through `ArctosCanHardwareInterface`.

- CAN interface env var: `ARCTOS_CAN_INTERFACE` (default: `can0`)
- Default motion command env vars:
  - `ARCTOS_DEFAULT_RPM` (default: `300`)
  - `ARCTOS_DEFAULT_ACCEL` (default: `10`)


ros2 run urdf_to_dh generate_dh --ros-args -p urdf_file:=/home/roach/ros2_ws/src/arctos/arctos_description/urdf/arctos.urdf

check catesian path in rviz, drag globe, to check target pose: 
  ros2 run tf2_ros tf2_echo base_link tool_link

set_0:
cansend can0 001#9293
cansend can0 002#9294
cansend can0 003#9295
cansend can0 004#9296
cansend can0 005#9297
cansend can0 006#9298


GCODE:
  git clone https://github.com/ArctosRobotics/GcodeCANBus.git
  python3 convert.py
  python3 send.py --file <generated>.txt
  python3 send.py --file verify_arc.txt --verbose --max-retries 5 --timeout 20 --no-speed-adjust

  Use an existing tool chain: draw in SVG, convert to G-code path (G0/G1), then run convert.py and send.py.
For smooth circles, set enough segment resolution (e.g., 50–200 segments) to avoid visible faceting.
For text (“dog”), convert text→path→G-code with flattening (curve to line segments), then scale/offset to your workspace.
Option A (best for you): Inkscape → G-code

Open SVG in Inkscape.
Convert text/paths:
Path -> Object to Path
Path -> Break Apart
Install a G-code extension:
J-Tech Photonics Laser Toolpath (free) or similar G-code output extension.
Export settings:
Use only G0/G1 (no Z if your converter is XY path only unless you want Z).
Set units to mm.
Reduce feed (F) for first tests (slow and safe).
Save .gcode.
Run:
python3 convert.py your_file.gcode
python3 send.py --file your_file.txt --no-speed-adjust
