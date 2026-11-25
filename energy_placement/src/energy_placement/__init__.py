"""
Reusable ML-driven Energy-Aware Workload Placement Package.

Contains only the runtime data contracts (`models.py`) and placement/inference
engine (`placer.py`) required to decide where a new task should be located.
"""

from .models import (
    PowerProfile,
    TaskInput,
    HostState,
    HostEnergyEvaluation,
    PlacementDecision,
)
from .placer import (
    TaskEnergyPredictor,
    EnergyAwarePlacementEngine,
)

__all__ = [
    "PowerProfile",
    "TaskInput",
    "HostState",
    "HostEnergyEvaluation",
    "PlacementDecision",
    "TaskEnergyPredictor",
    "EnergyAwarePlacementEngine",
]
