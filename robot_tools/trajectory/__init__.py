"""Legacy trajectory package.

Prefer imports from ``robot_tools.planning`` for the robotics-domain structure.
This package remains as a compatibility layer for older code.
"""

from .joint_path import generate_joint_path

try:
    from .trajectory_planner import TrajectoryPlanner, Interp
except ModuleNotFoundError:  # optional dependency via spatialmath
    TrajectoryPlanner = None
    Interp = None

from .path_optimizer import PathOptimizer
from .motion_patterns import MotionPatterns
from .traj_plan_lfpb import plan_traj_with_lfpb

__all__ = [
    'TrajectoryPlanner', 'PathOptimizer', 'MotionPatterns',
    'Interp', 'generate_joint_path', 'plan_traj_with_lfpb',
]
