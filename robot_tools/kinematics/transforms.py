import numpy as np
from numpy import ndarray
from spatialmath import SE3

class TransformationUtils:
    """Utility class for handling coordinate transformations and pose conversions."""

    @staticmethod
    def T2Pose(T: ndarray, seq="zyz", degrees=False) -> tuple:
        """
        Converts a 4x4 transformation matrix to a pose (position and orientation).

        Args:
            T: 4x4 NumPy array representing the transformation matrix.
            seq: Kept for API compatibility. Orientation is represented as ZYZ Euler.
            degrees: If True, returns Euler angles in degrees; otherwise, in radians.

        Returns:
            A tuple containing position and euler angles (x,y,z,rx,ry,rz)
        """
        SE3_T = SE3(T)
        position = SE3_T.t
        zyz_euler = SE3_T.eul(unit="deg" if degrees else "rad")
        return tuple(np.round(np.concatenate([position, zyz_euler]), 4).tolist())

    @staticmethod
    def pose2T(pose: tuple, seq="zyz", degrees=False) -> ndarray:
        """
        Convert position and orientation to transformation matrix.

        Args:
            pose: tuple containing (x,y,z) position and 3 rotation angles in ZYZ order
            seq: Kept for API compatibility
            degrees: If True, input rotation angles are degrees; otherwise radians.
        Returns:
            4x4 transformation matrix
        """
        x, y, z = pose[:3]
        alpha, beta, gamma = pose[3:6]
        unit = "deg" if degrees else "rad"
        T = SE3(x, y, z) * SE3.Eul(alpha, beta, gamma, unit=unit)
        return T.A
