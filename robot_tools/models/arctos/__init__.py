"""Arctos robot model and hardware-facing metadata."""

from .conversion import (
    axis_degrees_to_motor_revolutions,
    axis_degrees_to_steps,
    axis_steps_to_degrees,
)
from .hardware_interface import ArctosCanHardwareInterface
from .profile import ARCTOS_6DOF_SPEC, ArctosAxisSpec, ArctosSpec

def __getattr__(name):
    if name == "SmallRbtArm":
        from .model import SmallRbtArm

        return SmallRbtArm
    if name == "default_flange_to_tcp":
        from .tooling import default_flange_to_tcp

        return default_flange_to_tcp
    raise AttributeError(name)

__all__ = [
    "ARCTOS_6DOF_SPEC",
    "ArctosAxisSpec",
    "ArctosCanHardwareInterface",
    "ArctosSpec",
    "SmallRbtArm",
    "axis_degrees_to_motor_revolutions",
    "axis_degrees_to_steps",
    "axis_steps_to_degrees",
    "default_flange_to_tcp",
]
