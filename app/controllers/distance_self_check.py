"""Public entry point for distance self-check and color calibration."""

from .self_check_context import parse_args
from .self_check_recorder import SelfCheckRecorder
from .self_check_runtime import main

__all__ = ["SelfCheckRecorder", "main", "parse_args"]