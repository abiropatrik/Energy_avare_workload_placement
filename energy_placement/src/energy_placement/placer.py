"""
Reusable Energy-Aware Workload Placement Engine and Runtime Predictor.

Contains only the runtime inference and host-selection logic needed to decide
where a new task should be placed:
1. `TaskEnergyPredictor`: Loads trained Stage-1 (Duration) and Stage-2 (Marginal Energy)
   models and predicts task duration and marginal host energy consumption.
2. `EnergyAwarePlacementEngine`: Evaluates candidate hosts against CPU/RAM constraints
   and selects the host that minimizes total marginal energy consumption.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple
import joblib
import numpy as np

from .models import HostEnergyEvaluation, HostState, PlacementDecision, PowerProfile, TaskInput


class TaskEnergyPredictor:
    """
    Runtime ML predictor for task execution duration and marginal host energy consumption.

    Trained artifacts are produced by the separate `model_training` project and bundled
    at `DEFAULT_MODEL_PATH` (or loaded via `TaskEnergyPredictor.load(path)`).
    """

    DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "task_energy_predictor.joblib"

    DURATION_FEATURES = [
        "cpu_request_norm",
        "ram_request_norm",
        "cpu_ram_ratio",
        "log_cpu_request",
        "log_ram_request",
        "max_cpu_usage_norm",
        "cycles_per_instruction",
        "memory_accesses_per_instruction",
        "priority",
        "scheduling_class",
        "collection_type",
        "submit_window_phase",
    ]

    ENERGY_FEATURES = [
        "delta_cpu_util",
        "expected_duration_sec",
        "host_current_cpu_util",
        "host_projected_cpu_util",
        "host_total_cores",
        "p_idle_scaled_watts",
        "p_dyn_range_scaled_watts",
        "r_exponent",
    ]

    def __init__(
        self,
        duration_model: Any = None,
        energy_model: Any = None,
        default_duration_sec: float = 298.8,
        default_cpi: float = 2.5,
        default_mai: float = 0.01,
    ) -> None:
        self.duration_model = duration_model
        self.energy_model = energy_model
        self.is_fitted = duration_model is not None and energy_model is not None
        self.default_duration_sec = default_duration_sec
        self.default_cpi = default_cpi
        self.default_mai = default_mai

    def _build_duration_feature_row(
        self,
        cpu_req: float,
        ram_req: float,
        max_cpu: Optional[float],
        cpi: Optional[float],
        mai: Optional[float],
        priority: int,
        sched_class: int,
        collection_type: int,
        submit_time_sec: float,
    ) -> List[float]:
        cpu_c = max(1e-6, float(cpu_req))
        ram_c = max(1e-6, float(ram_req))
        max_cpu_val = float(max_cpu) if max_cpu is not None and max_cpu > 0 else cpu_c
        cpi_val = float(cpi) if cpi is not None and cpi > 0 else self.default_cpi
        mai_val = float(mai) if mai is not None and mai > 0 else self.default_mai
        return [
            cpu_c,
            ram_c,
            cpu_c / ram_c,
            float(np.log10(cpu_c)),
            float(np.log10(ram_c)),
            max_cpu_val,
            cpi_val,
            mai_val,
            float(priority),
            float(sched_class),
            float(collection_type),
            float((submit_time_sec % 3600.0) / 3600.0),
        ]

    @staticmethod
    def _build_energy_feature_row(
        delta_cpu_util: float,
        duration_sec: float,
        host_current_cpu_util: float,
        host_total_cores: int,
        power_profile: PowerProfile,
    ) -> List[float]:
        u0 = min(1.0, max(0.0, float(host_current_cpu_util)))
        du = min(1.0 - u0, max(1e-6, float(delta_cpu_util)))
        u1 = min(1.0, u0 + du)
        dur = max(0.1, float(duration_sec))
        p_idle_scaled = power_profile.p_idle_watts * power_profile.alpha_pue
        p_dyn_scaled = (power_profile.p_busy_watts - power_profile.p_idle_watts) * power_profile.alpha_pue
        return [
            du,
            dur,
            u0,
            u1,
            float(host_total_cores),
            p_idle_scaled,
            p_dyn_scaled,
            float(power_profile.r_exponent),
        ]

    def predict_duration_sec(self, task: TaskInput, reference_mips: float = 8000.0) -> Tuple[float, bool]:
        """
        Determine task execution duration (seconds).
        Returns (duration_sec, was_predicted_by_ml).
        """
        if task.expected_duration_sec is not None and task.expected_duration_sec > 0:
            return float(task.expected_duration_sec), False

        if task.estimated_mi is not None and task.estimated_mi > 0:
            req_mips = task.requested_mips or max(1.0, task.cpu_request_norm * reference_mips)
            return float(task.estimated_mi / max(1.0, req_mips)), False

        if not self.is_fitted or self.duration_model is None:
            return self.default_duration_sec, True

        x = np.array(
            [
                self._build_duration_feature_row(
                    cpu_req=task.cpu_request_norm,
                    ram_req=task.ram_request_norm,
                    max_cpu=task.max_cpu_usage_norm,
                    cpi=task.cycles_per_instruction,
                    mai=task.memory_accesses_per_instruction,
                    priority=task.priority,
                    sched_class=task.scheduling_class,
                    collection_type=task.collection_type,
                    submit_time_sec=task.submit_time_sec,
                )
            ],
            dtype=np.float64,
        )
        pred_sec = float(self.duration_model.predict(x)[0])
        return max(1.0, pred_sec), True

    def evaluate_task_on_host(
        self,
        task: TaskInput,
        host: HostState,
        max_cpu_util_threshold: float = 0.95,
        max_ram_util_threshold: float = 0.95,
        reference_max_cores: int = 8,
    ) -> HostEnergyEvaluation:
        """
        Predict the marginal energy delta (dynamic energy + wake-up idle penalty if sleeping)
        for placing `task` onto `host`.
        """
        req_mips = task.requested_mips
        if req_mips is None:
            req_mips = max(1.0, task.cpu_request_norm * reference_max_cores * host.core_mips)

        delta_cpu_util = req_mips / max(1.0, host.total_mips_capacity)
        delta_ram_util = task.ram_request_norm / max(0.05, host.ram_capacity_norm)

        new_cpu_util = host.current_cpu_util + delta_cpu_util
        new_ram_util = host.current_ram_util + delta_ram_util

        duration_sec, _ = self.predict_duration_sec(
            task, reference_mips=reference_max_cores * host.core_mips
        )

        is_empty_host = host.current_cpu_util <= 1e-9 and host.current_ram_util <= 1e-9
        eff_cpu_thresh = max(max_cpu_util_threshold, min(1.0, delta_cpu_util)) if is_empty_host else max_cpu_util_threshold
        eff_ram_thresh = max(max_ram_util_threshold, min(1.0, delta_ram_util)) if is_empty_host else max_ram_util_threshold

        if new_cpu_util > eff_cpu_thresh:
            return HostEnergyEvaluation(
                host_id=host.host_id,
                feasible=False,
                infeasibility_reason=f"CPU utilization {new_cpu_util:.2%} exceeds threshold {max_cpu_util_threshold:.2%}",
                predicted_duration_sec=duration_sec,
                predicted_delta_cpu_util=delta_cpu_util,
                new_host_cpu_util=new_cpu_util,
                predicted_dynamic_energy_joules=float("inf"),
                predicted_wakeup_energy_joules=float("inf"),
                predicted_total_marginal_energy_joules=float("inf"),
            )

        if new_ram_util > eff_ram_thresh:
            return HostEnergyEvaluation(
                host_id=host.host_id,
                feasible=False,
                infeasibility_reason=f"RAM utilization {new_ram_util:.2%} exceeds threshold {max_ram_util_threshold:.2%}",
                predicted_duration_sec=duration_sec,
                predicted_delta_cpu_util=delta_cpu_util,
                new_host_cpu_util=new_cpu_util,
                predicted_dynamic_energy_joules=float("inf"),
                predicted_wakeup_energy_joules=float("inf"),
                predicted_total_marginal_energy_joules=float("inf"),
            )

        x = np.array(
            [
                self._build_energy_feature_row(
                    delta_cpu_util=delta_cpu_util,
                    duration_sec=duration_sec,
                    host_current_cpu_util=host.current_cpu_util,
                    host_total_cores=host.total_cores,
                    power_profile=host.power_profile,
                )
            ],
            dtype=np.float64,
        )

        pred_log = float(self.energy_model.predict(x)[0])
        pred_dynamic_joules = float(np.expm1(np.clip(pred_log, 0.0, 30.0)))

        wakeup_joules = 0.0
        if not host.is_active:
            wakeup_watts = host.power_profile.evaluate_wakeup_delta_watts()
            wakeup_joules = wakeup_watts * duration_sec

        total_marginal_joules = pred_dynamic_joules + wakeup_joules

        return HostEnergyEvaluation(
            host_id=host.host_id,
            feasible=True,
            infeasibility_reason=None,
            predicted_duration_sec=round(duration_sec, 3),
            predicted_delta_cpu_util=round(delta_cpu_util, 6),
            new_host_cpu_util=round(new_cpu_util, 6),
            predicted_dynamic_energy_joules=round(pred_dynamic_joules, 4),
            predicted_wakeup_energy_joules=round(wakeup_joules, 4),
            predicted_total_marginal_energy_joules=round(total_marginal_joules, 4),
        )

    def save(self, path: Optional[str | Path] = None) -> None:
        target = Path(path) if path is not None else self.DEFAULT_MODEL_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "TaskEnergyPredictor":
        target = Path(path) if path is not None else cls.DEFAULT_MODEL_PATH
        return joblib.load(target)


class EnergyAwarePlacementEngine:
    """
    Platform-agnostic placement engine that selects the most energy-efficient host for a task.
    Automatically loads the bundled pre-trained `TaskEnergyPredictor` when `predictor` is omitted.
    """

    def __init__(
        self,
        predictor: Optional[TaskEnergyPredictor] = None,
        max_cpu_util_threshold: float = 0.90,
        max_ram_util_threshold: float = 0.90,
        reference_max_cores: int = 8,
    ) -> None:
        self.predictor = predictor if predictor is not None else TaskEnergyPredictor.load()
        self.max_cpu_util_threshold = max_cpu_util_threshold
        self.max_ram_util_threshold = max_ram_util_threshold
        self.reference_max_cores = reference_max_cores

    @classmethod
    def from_model_path(
        cls,
        model_path: Optional[str | Path] = None,
        max_cpu_util_threshold: float = 0.90,
        max_ram_util_threshold: float = 0.90,
        reference_max_cores: int = 8,
    ) -> "EnergyAwarePlacementEngine":
        """Convenience constructor that loads a trained `TaskEnergyPredictor` from disk (defaults to bundled model)."""
        predictor = TaskEnergyPredictor.load(model_path)
        return cls(
            predictor=predictor,
            max_cpu_util_threshold=max_cpu_util_threshold,
            max_ram_util_threshold=max_ram_util_threshold,
            reference_max_cores=reference_max_cores,
        )

    def select_host(
        self,
        task: TaskInput,
        candidate_hosts: Sequence[HostState],
        include_all_evaluations: bool = False,
    ) -> PlacementDecision:
        """
        Evaluate all candidate hosts and pick the one with minimum predicted marginal energy.
        Vectorized batch prediction is used for fast evaluation across 100+ hosts.
        """
        if not candidate_hosts:
            return PlacementDecision(
                task_id=task.task_id,
                selected_host_id=None,
                predicted_marginal_energy_joules=None,
                predicted_dynamic_energy_joules=None,
                predicted_wakeup_energy_joules=None,
                predicted_duration_sec=0.0,
                duration_was_predicted=False,
                candidate_evaluations=[],
            )

        ref_mips = self.reference_max_cores * candidate_hosts[0].core_mips
        duration_sec, duration_was_predicted = self.predictor.predict_duration_sec(
            task, reference_mips=ref_mips
        )

        feasible_indices: List[int] = []
        feature_rows: List[List[float]] = []
        delta_cpus: List[float] = []
        new_cpus: List[float] = []
        evaluations: List[Optional[HostEnergyEvaluation]] = [None] * len(candidate_hosts)

        for idx, host in enumerate(candidate_hosts):
            req_mips = task.requested_mips
            if req_mips is None:
                req_mips = max(1.0, task.cpu_request_norm * self.reference_max_cores * host.core_mips)

            delta_cpu = req_mips / max(1.0, host.total_mips_capacity)
            delta_ram = task.ram_request_norm / max(0.05, host.ram_capacity_norm)
            new_cpu = host.current_cpu_util + delta_cpu
            new_ram = host.current_ram_util + delta_ram

            is_empty_host = host.current_cpu_util <= 1e-9 and host.current_ram_util <= 1e-9
            eff_cpu_thresh = max(self.max_cpu_util_threshold, min(1.0, delta_cpu)) if is_empty_host else self.max_cpu_util_threshold
            eff_ram_thresh = max(self.max_ram_util_threshold, min(1.0, delta_ram)) if is_empty_host else self.max_ram_util_threshold

            if new_cpu > eff_cpu_thresh:
                evaluations[idx] = HostEnergyEvaluation(
                    host_id=host.host_id,
                    feasible=False,
                    infeasibility_reason=f"CPU {new_cpu:.2%} > {self.max_cpu_util_threshold:.2%}",
                    predicted_duration_sec=round(duration_sec, 3),
                    predicted_delta_cpu_util=round(delta_cpu, 6),
                    new_host_cpu_util=round(new_cpu, 6),
                    predicted_dynamic_energy_joules=float("inf"),
                    predicted_wakeup_energy_joules=float("inf"),
                    predicted_total_marginal_energy_joules=float("inf"),
                )
                continue

            if new_ram > eff_ram_thresh:
                evaluations[idx] = HostEnergyEvaluation(
                    host_id=host.host_id,
                    feasible=False,
                    infeasibility_reason=f"RAM {new_ram:.2%} > {self.max_ram_util_threshold:.2%}",
                    predicted_duration_sec=round(duration_sec, 3),
                    predicted_delta_cpu_util=round(delta_cpu, 6),
                    new_host_cpu_util=round(new_cpu, 6),
                    predicted_dynamic_energy_joules=float("inf"),
                    predicted_wakeup_energy_joules=float("inf"),
                    predicted_total_marginal_energy_joules=float("inf"),
                )
                continue

            feasible_indices.append(idx)
            delta_cpus.append(delta_cpu)
            new_cpus.append(new_cpu)
            feature_rows.append(
                self.predictor._build_energy_feature_row(
                    delta_cpu_util=delta_cpu,
                    duration_sec=duration_sec,
                    host_current_cpu_util=host.current_cpu_util,
                    host_total_cores=host.total_cores,
                    power_profile=host.power_profile,
                )
            )

        if feasible_indices:
            X_batch = np.array(feature_rows, dtype=np.float64)
            pred_logs = self.predictor.energy_model.predict(X_batch)
            pred_dyn_batch = np.expm1(np.clip(pred_logs, 0.0, 30.0))

            for b_i, host_idx in enumerate(feasible_indices):
                host = candidate_hosts[host_idx]
                dyn_j = float(pred_dyn_batch[b_i])
                wakeup_j = 0.0
                if not host.is_active:
                    wakeup_watts = host.power_profile.evaluate_wakeup_delta_watts()
                    wakeup_j = wakeup_watts * duration_sec
                total_j = dyn_j + wakeup_j

                evaluations[host_idx] = HostEnergyEvaluation(
                    host_id=host.host_id,
                    feasible=True,
                    infeasibility_reason=None,
                    predicted_duration_sec=round(duration_sec, 3),
                    predicted_delta_cpu_util=round(delta_cpus[b_i], 6),
                    new_host_cpu_util=round(new_cpus[b_i], 6),
                    predicted_dynamic_energy_joules=round(dyn_j, 4),
                    predicted_wakeup_energy_joules=round(wakeup_j, 4),
                    predicted_total_marginal_energy_joules=round(total_j, 4),
                )

        final_evals = [e for e in evaluations if e is not None]
        feasible_evals = [e for e in final_evals if e.feasible]

        if not feasible_evals:
            return PlacementDecision(
                task_id=task.task_id,
                selected_host_id=None,
                predicted_marginal_energy_joules=None,
                predicted_dynamic_energy_joules=None,
                predicted_wakeup_energy_joules=None,
                predicted_duration_sec=round(duration_sec, 3),
                duration_was_predicted=duration_was_predicted,
                candidate_evaluations=final_evals if include_all_evaluations else [],
            )

        # Tie-breaking: minimum predicted total marginal energy, then highest current CPU utilization (consolidation)
        host_util_map = {h.host_id: h.current_cpu_util for h in candidate_hosts}
        best = min(
            feasible_evals,
            key=lambda e: (
                e.predicted_total_marginal_energy_joules,
                -host_util_map.get(e.host_id, 0.0),
            ),
        )

        sorted_evals = sorted(
            final_evals,
            key=lambda e: (not e.feasible, e.predicted_total_marginal_energy_joules),
        )

        return PlacementDecision(
            task_id=task.task_id,
            selected_host_id=best.host_id,
            predicted_marginal_energy_joules=best.predicted_total_marginal_energy_joules,
            predicted_dynamic_energy_joules=best.predicted_dynamic_energy_joules,
            predicted_wakeup_energy_joules=best.predicted_wakeup_energy_joules,
            predicted_duration_sec=round(duration_sec, 3),
            duration_was_predicted=duration_was_predicted,
            candidate_evaluations=sorted_evals if include_all_evaluations else sorted_evals[:5],
        )
