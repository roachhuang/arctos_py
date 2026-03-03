"""Arctos robot metadata and conversion helpers."""

from .profile import ARCTOS_6DOF_SPEC, ArctosAxisSpec, ArctosSpec
from .conversion import (
    axis_degrees_to_motor_revolutions,
    axis_degrees_to_steps,
    axis_steps_to_degrees,
)
from .mks_servo_driver import CANCommands, MksServoDriver
from .hardware_interface import ArctosCanHardwareInterface

__all__ = [
    "ARCTOS_6DOF_SPEC",
    "ArctosAxisSpec",
    "ArctosSpec",
    "axis_degrees_to_motor_revolutions",
    "axis_degrees_to_steps",
    "axis_steps_to_degrees",
    "CANCommands",
    "MksServoDriver",
    "ArctosCanHardwareInterface",
]
