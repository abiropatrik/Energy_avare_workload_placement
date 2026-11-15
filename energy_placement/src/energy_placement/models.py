"""
Data contracts and input/output schemas for the reusable Energy-Aware Workload Placement component.

Designed to be simulator- and platform-agnostic so the component can be used with:
- CloudSim Plus (Java) via REST/CLI bridge
- Python discrete-event simulators
- Real cluster schedulers (e.g., Kubernetes custom scheduler plugins)
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class PowerProfile:
    """
    Hardware power model parameters for a physical host (Fan et al. non-linear model).
    - Active state (is_active=True):
        P(u) = alpha_pue * [p_idle_watts + (p_busy_watts - p_idle_watts) * (2*u - u^r_exponent)]
    - Sleep / Standby state (is_active=False):
        P_sleep = alpha_pue * p_sleep_watts
      (Set p_sleep_watts = p_idle_watts if hosts never sleep and always draw P_idle;
       set p_sleep_watts = 15..30 W for realistic ACPI S3 / standby server power.)
    """
    p_idle_watts: float = 100.0
    p_busy_watts: float = 200.0
    r_exponent: float = 1.4
    alpha_pue: float = 1.0
    p_sleep_watts: float = 20.0

    def evaluate_power_watts(self, cpu_util: float, is_active: bool = True) -> float:
        """Compute instantaneous host power in Watts at utilization u in [0, 1]."""
        if not is_active:
            return self.p_sleep_watts * self.alpha_pue
        u = min(1.0, max(0.0, float(cpu_util)))
        if u <= 0.0:
            return self.p_idle_watts * self.alpha_pue
        if u >= 1.0:
            return self.p_busy_watts * self.alpha_pue
        non_linear = (2.0 * u) - (u ** self.r_exponent)
        return (self.p_idle_watts + (self.p_busy_watts - self.p_idle_watts) * non_linear) * self.alpha_pue

    def evaluate_wakeup_delta_watts(self) -> float:
        """Extra static power (Watts) incurred when waking a host from sleep to active idle."""
        return max(0.0, (self.p_idle_watts - self.p_sleep_watts) * self.alpha_pue)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PowerProfile":
        return cls(
            p_idle_watts=float(data.get("p_idle_watts", data.get("p_idle", 100.0))),
            p_busy_watts=float(data.get("p_busy_watts", data.get("p_busy", 200.0))),
            r_exponent=float(data.get("r_exponent", data.get("r_param", 1.4))),
            alpha_pue=float(data.get("alpha_pue", data.get("alpha", 1.0))),
            p_sleep_watts=float(data.get("p_sleep_watts", data.get("p_sleep", 20.0))),
        )


@dataclass
class TaskInput:
    """
    Input parameters representing a task / VM / cloudlet to be placed.

    Supports both:
    1. Known duration / instruction length (`expected_duration_sec` or `estimated_mi` provided)
    2. Unknown duration at submission time (`expected_duration_sec=None` and `estimated_mi=None`),
       where the Stage-1 ML model predicts duration from submission & usage profile features.
    """
    task_id: str | int
    cpu_request_norm: float                      # Normalized CPU request (0.0 to 1.0+)
    ram_request_norm: float = 0.01               # Normalized RAM request (0.0 to 1.0)
    requested_mips: Optional[float] = None       # Optional explicit MIPS demand
    expected_duration_sec: Optional[float] = None # Optional known/estimated runtime (seconds)
    estimated_mi: Optional[float] = None         # Optional known/estimated total instructions (MI)
    priority: int = 0                            # Task priority from instance_events (e.g., 0..450)
    scheduling_class: int = 0                    # Latency sensitivity from instance_events (0..3)
    collection_type: int = 0                     # 0 = production/service, 1 = batch
    max_cpu_usage_norm: Optional[float] = None   # Optional peak CPU usage from historical profile
    cycles_per_instruction: Optional[float] = None # Optional CPI from hardware counters
    memory_accesses_per_instruction: Optional[float] = None # Optional MAI from hardware counters
    submit_time_sec: float = 0.0                 # Submission timestamp (seconds from window start)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskInput":
        return cls(
            task_id=data.get("task_id", "unknown"),
            cpu_request_norm=float(data["cpu_request_norm"]),
            ram_request_norm=float(data.get("ram_request_norm", 0.01)),
            requested_mips=float(data["requested_mips"]) if data.get("requested_mips") is not None else None,
            expected_duration_sec=float(data["expected_duration_sec"]) if data.get("expected_duration_sec") is not None else None,
            estimated_mi=float(data["estimated_mi"]) if data.get("estimated_mi") is not None else None,
            priority=int(data.get("priority", 0)),
            scheduling_class=int(data.get("scheduling_class", 0)),
            collection_type=int(data.get("collection_type", 0)),
            max_cpu_usage_norm=float(data["max_cpu_usage_norm"]) if data.get("max_cpu_usage_norm") is not None else None,
            cycles_per_instruction=float(data["cycles_per_instruction"]) if data.get("cycles_per_instruction") is not None else None,
            memory_accesses_per_instruction=float(data["memory_accesses_per_instruction"]) if data.get("memory_accesses_per_instruction") is not None else None,
            submit_time_sec=float(data.get("submit_time_sec", 0.0)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HostState:
    """
    Input parameters representing a candidate physical host at placement time.
    """
    host_id: str | int
    total_cores: int = 8
    core_mips: float = 1000.0
    total_ram_mb: float = 16384.0
    cpu_capacity_norm: float = 1.0      # Relative CPU capacity from sample_machine_events.parquet
    ram_capacity_norm: float = 1.0      # Relative RAM capacity from sample_machine_events.parquet
    current_cpu_util: float = 0.0       # Current CPU utilization in [0.0, 1.0] BEFORE placing task
    current_ram_util: float = 0.0       # Current RAM utilization in [0.0, 1.0] BEFORE placing task
    is_active: bool = True              # True if host is in active/idle state; False if in sleep/standby state
    active_task_count: int = 0          # Number of currently running tasks/VMs on this host
    pdu_id: str = "pdu_default"         # PDU identifier from sample_machine_to_pdu_mapping.parquet
    platform_id: str = "PLATFORM_1"     # Hardware platform ID from sample_machine_events.parquet
    pdu_measured_power_util: float = 0.65 # Historical PDU power utilization from sample_pdu_tables.parquet
    power_profile: PowerProfile = field(default_factory=PowerProfile)

    @property
    def total_mips_capacity(self) -> float:
        return float(self.total_cores) * float(self.core_mips)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HostState":
        pp_data = data.get("power_profile", {})
        power_profile = pp_data if isinstance(pp_data, PowerProfile) else PowerProfile.from_dict(pp_data)
        return cls(
            host_id=data["host_id"],
            total_cores=int(data.get("total_cores", 8)),
            core_mips=float(data.get("core_mips", 1000.0)),
            total_ram_mb=float(data.get("total_ram_mb", 16384.0)),
            cpu_capacity_norm=float(data.get("cpu_capacity_norm", 1.0)),
            ram_capacity_norm=float(data.get("ram_capacity_norm", 1.0)),
            current_cpu_util=float(data.get("current_cpu_util", 0.0)),
            current_ram_util=float(data.get("current_ram_util", 0.0)),
            is_active=bool(data.get("is_active", True)),
            active_task_count=int(data.get("active_task_count", 0)),
            pdu_id=str(data.get("pdu_id", "pdu_default")),
            platform_id=str(data.get("platform_id", "PLATFORM_1")),
            pdu_measured_power_util=float(data.get("pdu_measured_power_util", 0.65)),
            power_profile=power_profile,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HostEnergyEvaluation:
    """
    Predicted energy impact of placing a specific TaskInput on a specific HostState.
    """
    host_id: str | int
    feasible: bool
    infeasibility_reason: Optional[str]
    predicted_duration_sec: float
    predicted_delta_cpu_util: float
    new_host_cpu_util: float
    predicted_dynamic_energy_joules: float
    predicted_wakeup_energy_joules: float
    predicted_total_marginal_energy_joules: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PlacementDecision:
    """
    Output of the reusable Energy-Aware Workload Placement component.
    """
    task_id: str | int
    selected_host_id: Optional[str | int]
    predicted_marginal_energy_joules: Optional[float]
    predicted_dynamic_energy_joules: Optional[float]
    predicted_wakeup_energy_joules: Optional[float]
    predicted_duration_sec: float
    duration_was_predicted: bool
    candidate_evaluations: List[HostEnergyEvaluation] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "selected_host_id": self.selected_host_id,
            "predicted_marginal_energy_joules": self.predicted_marginal_energy_joules,
            "predicted_dynamic_energy_joules": self.predicted_dynamic_energy_joules,
            "predicted_wakeup_energy_joules": self.predicted_wakeup_energy_joules,
            "predicted_duration_sec": self.predicted_duration_sec,
            "duration_was_predicted": self.duration_was_predicted,
            "candidate_evaluations": [c.to_dict() for c in self.candidate_evaluations],
        }
