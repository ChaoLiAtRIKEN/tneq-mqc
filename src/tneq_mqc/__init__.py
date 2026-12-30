"""MQC3 optical tensor inference. Register the strategy if TNEQ is installed."""

from importlib.util import find_spec

from .born import MPSBorn
from .calibration import PathCalibration, compile_calibrated, decode_calibrated
from .engine import OpticalEngine, current_engine, use_engine
from .executors import FiniteShotSimulator, GaussianSimulator
from .hardware import HardwareExecutor

__all__ = [
    "FiniteShotSimulator",
    "GaussianSimulator",
    "HardwareExecutor",
    "MPSBorn",
    "OpticalEngine",
    "PathCalibration",
    "compile_calibrated",
    "current_engine",
    "decode_calibrated",
    "use_engine",
]

if find_spec("tneq_qc") is not None:
    from . import strategy as strategy
