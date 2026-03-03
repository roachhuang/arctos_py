"""Joint/motor conversion helpers for Arctos."""

from .profile import ArctosAxisSpec


def _ratio(axis: ArctosAxisSpec, use_software_reduction: bool) -> float:
    """Select active conversion ratio based on the integration path."""
    return axis.software_joint_reduction if use_software_reduction else axis.gear_ratio_motor_to_joint


def axis_degrees_to_motor_revolutions(
    axis_degrees: float,
    axis: ArctosAxisSpec,
    use_software_reduction: bool = False,
) -> float:
    """Convert joint-axis degrees to motor revolutions.

    Args:
        axis_degrees: Joint angle in degrees.
        axis: Axis specification from the Arctos profile.
        use_software_reduction: Use `software_joint_reduction` when a higher-level
            stack expects reduced ratios (e.g. some legacy GUI paths).
    """
    return (axis_degrees / 360.0) * _ratio(axis, use_software_reduction)


def axis_degrees_to_steps(
    axis_degrees: float,
    axis: ArctosAxisSpec,
    microsteps: int = 32,
    step_angle_deg: float = 1.8,
    use_software_reduction: bool = False,
) -> float:
    """Convert joint-axis degrees to motor microsteps."""
    motor_revolutions = axis_degrees_to_motor_revolutions(
        axis_degrees, axis, use_software_reduction=use_software_reduction
    )
    steps_per_motor_rev = (360.0 / step_angle_deg) * microsteps
    return motor_revolutions * steps_per_motor_rev


def axis_steps_to_degrees(
    steps: float,
    axis: ArctosAxisSpec,
    microsteps: int = 32,
    step_angle_deg: float = 1.8,
    use_software_reduction: bool = False,
) -> float:
    """Convert motor microsteps back to joint-axis degrees."""
    steps_per_motor_rev = (360.0 / step_angle_deg) * microsteps
    motor_revolutions = steps / steps_per_motor_rev
    return (motor_revolutions / _ratio(axis, use_software_reduction)) * 360.0
