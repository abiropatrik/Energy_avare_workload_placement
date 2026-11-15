"""
Reusable Energy-Aware Workload Placement Engine.

Given an incoming `TaskInput` and a list of candidate `HostState` objects:
1. Filters hosts by CPU and RAM capacity thresholds.
2. Uses `TaskEnergyPredictor` to estimate each candidate host's marginal energy delta
   (non-linear dynamic energy delta + wake-up idle penalty if the host is currently sleeping).
3. Selects the host that minimizes total marginal energy consumption.
"""

from __future__ import annotations
from typing import List, Optional, Sequence
import numpy as np

from .models import HostEnergyEvaluation, HostState, PlacementDecision, TaskInput
from .predictor import TaskEnergyPredictor


class EnergyAwarePlacementEngine:
    """
    Platform-agnostic placement engine that selects the most energy-efficient host for a task.
    """

    def __init__(
        self,
        predictor: TaskEnergyPredictor,
        max_cpu_util_threshold: float = 0.90,
        max_ram_util_threshold: float = 0.90,
        reference_max_cores: int = 8,
    ) -> None:
        self.predictor = predictor
        self.max_cpu_util_threshold = max_cpu_util_threshold
        self.max_ram_util_threshold = max_ram_util_threshold
        self.reference_max_cores = reference_max_cores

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

            if new_cpu > self.max_cpu_util_threshold:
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

            if new_ram > self.max_ram_util_threshold:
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
