"""
Two-Stage Machine Learning Pipeline for Task Energy Prediction.

Stage 1 (DurationEstimator):
    When a task's expected duration / instruction count (MI) is NOT known at placement time,
    predicts expected duration (seconds) from submission & trace profile features extracted from
    `sample_instance_events.parquet` and `sample_instance_usage.parquet`:
    [cpu_request_norm, ram_request_norm, cpu_ram_ratio, log_cpu_req, log_ram_req,
     max_cpu_usage_norm, cycles_per_instruction, memory_accesses_per_instruction,
     priority, scheduling_class, collection_type, submit_window_phase]

Stage 2 (MarginalEnergyRegressor):
    Predicts the marginal dynamic energy (Joules) that a task will consume on a candidate host:
    Features:
    - Task features: delta_cpu_util, expected_duration_sec, cpu_time_core_sec
    - Host features: current_cpu_util (u_0), projected_cpu_util (u_0 + delta_u), total_cores
    - Power/PDU features: p_idle_scaled_watts, p_dyn_range_scaled_watts, r_exponent, pdu_measured_power_util
    Target:
    - Marginal dynamic energy (Joules) = [P(u_0 + delta_u) - P(u_0)] * duration
    Plus deterministic wake-up penalty if the candidate host is currently sleeping (!is_active).
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from .log_parser import ParsedCloudletRecord
from .models import HostEnergyEvaluation, HostState, PowerProfile, TaskInput


@dataclass
class ModelTrainingReport:
    duration_model_r2: float
    duration_model_mae_sec: float
    energy_model_cv_r2_mean: float
    energy_model_cv_r2_std: float
    energy_model_cv_mae_joules: float
    energy_model_cv_rmse_joules: float
    energy_model_cv_mape_pct: float
    training_samples_real: int
    training_samples_augmented: int
    feature_importances: Dict[str, float]


class TaskEnergyPredictor:
    """
    Reusable ML predictor for task marginal energy consumption on candidate hosts.
    """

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
        "cpu_time_core_sec",
        "host_current_cpu_util",
        "host_projected_cpu_util",
        "host_total_cores",
        "p_idle_scaled_watts",
        "p_dyn_range_scaled_watts",
        "r_exponent",
    ]

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.duration_model = HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.05,
            max_depth=6,
            random_state=random_state,
        )
        self.energy_model = HistGradientBoostingRegressor(
            max_iter=350,
            learning_rate=0.05,
            max_depth=8,
            min_samples_leaf=10,
            l2_regularization=1e-3,
            random_state=random_state,
        )
        self.rf_importance_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_fitted = False
        self.default_duration_sec = 298.8
        self.default_cpi = 2.5
        self.default_mai = 0.01
        self.training_report: Optional[ModelTrainingReport] = None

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
        cpu_time_core_sec = du * host_total_cores * dur
        return [
            du,
            dur,
            cpu_time_core_sec,
            u0,
            u1,
            float(host_total_cores),
            p_idle_scaled,
            p_dyn_scaled,
            float(power_profile.r_exponent),
        ]

    def fit_from_parsed_log(
        self,
        cloudlets: Sequence[ParsedCloudletRecord],
        base_power_profile: PowerProfile,
        augment_utilization_states: int = 8,
    ) -> ModelTrainingReport:
        """
        Train both Stage-1 (Duration) and Stage-2 (Marginal Energy) models using
        parsed Cloudlet records enriched from the 5 Parquet files in workload/google-traces.
        """
        rng = np.random.default_rng(self.random_state)

        self.default_cpi = float(np.median([c.cycles_per_instruction for c in cloudlets]))
        self.default_mai = float(np.median([c.memory_accesses_per_instruction for c in cloudlets]))

        # 1. Stage-1: Duration model training using Parquet metadata
        X_dur = np.array(
            [
                self._build_duration_feature_row(
                    cpu_req=c.cpu_request_norm,
                    ram_req=c.ram_request_norm,
                    max_cpu=c.max_cpu_usage_norm,
                    cpi=c.cycles_per_instruction,
                    mai=c.memory_accesses_per_instruction,
                    priority=c.priority,
                    sched_class=c.scheduling_class,
                    collection_type=c.collection_type,
                    submit_time_sec=c.submit_time_sec,
                )
                for c in cloudlets
            ],
            dtype=np.float64,
        )
        y_dur = np.array([c.exec_time_sec for c in cloudlets], dtype=np.float64)
        self.default_duration_sec = float(np.median(y_dur))
        self.duration_model.fit(X_dur, y_dur)
        dur_preds = self.duration_model.predict(X_dur)
        dur_r2 = float(r2_score(y_dur, dur_preds))
        dur_mae = float(mean_absolute_error(y_dur, dur_preds))

        # 2. Stage-2: Marginal Energy dataset (Real log states + Counterfactual consolidation states)
        X_energy_list: List[List[float]] = []
        y_energy_list: List[float] = []

        for c in cloudlets:
            X_energy_list.append(
                self._build_energy_feature_row(
                    delta_cpu_util=c.delta_cpu_util,
                    duration_sec=c.exec_time_sec,
                    host_current_cpu_util=c.bg_host_cpu_util,
                    host_total_cores=c.host_cores,
                    power_profile=base_power_profile,
                )
            )
            y_energy_list.append(max(1e-4, c.marginal_dynamic_energy_joules))

        n_real = len(X_energy_list)

        for c in cloudlets:
            for _ in range(augment_utilization_states):
                cores = int(rng.choice([4, 5, 6, 8, 16]))
                effective_mips = c.cloudlet_len_mi / max(0.1, c.exec_time_sec)
                du = min(0.85, max(1e-5, effective_mips / (cores * 1000.0)))
                max_u0 = max(0.01, 0.98 - du)
                u0 = float(rng.uniform(0.0, max_u0))

                if rng.random() < 0.7:
                    pp = base_power_profile
                else:
                    pp = PowerProfile(
                        p_idle_watts=float(rng.uniform(80.0, 150.0)),
                        p_busy_watts=float(rng.uniform(180.0, 300.0)),
                        r_exponent=float(rng.uniform(1.2, 1.7)),
                        alpha_pue=float(rng.uniform(1.0, 12.0)),
                    )

                p_with = pp.evaluate_power_watts(u0 + du, is_active=True)
                p_without = pp.evaluate_power_watts(u0, is_active=True)
                marginal_j = max(1e-4, (p_with - p_without) * c.exec_time_sec)

                X_energy_list.append(
                    self._build_energy_feature_row(
                        delta_cpu_util=du,
                        duration_sec=c.exec_time_sec,
                        host_current_cpu_util=u0,
                        host_total_cores=cores,
                        power_profile=pp,
                    )
                )
                y_energy_list.append(marginal_j)

        X_energy = np.array(X_energy_list, dtype=np.float64)
        y_energy = np.array(y_energy_list, dtype=np.float64)
        y_energy_log = np.log1p(y_energy)

        kf = KFold(n_splits=5, shuffle=True, random_state=self.random_state)
        cv_r2, cv_mae, cv_rmse, cv_mape = [], [], [], []
        for train_idx, val_idx in kf.split(X_energy):
            fold_model = HistGradientBoostingRegressor(
                max_iter=350,
                learning_rate=0.05,
                max_depth=8,
                min_samples_leaf=10,
                l2_regularization=1e-3,
                random_state=self.random_state,
            )
            fold_model.fit(X_energy[train_idx], y_energy_log[train_idx])
            val_pred_log = fold_model.predict(X_energy[val_idx])
            val_pred = np.expm1(np.clip(val_pred_log, 0.0, 30.0))
            val_true = y_energy[val_idx]

            cv_r2.append(r2_score(val_true, val_pred))
            cv_mae.append(mean_absolute_error(val_true, val_pred))
            cv_rmse.append(np.sqrt(mean_squared_error(val_true, val_pred)))
            cv_mape.append(np.mean(np.abs(val_true - val_pred) / np.maximum(1.0, val_true)) * 100.0)

        self.energy_model.fit(X_energy, y_energy_log)
        self.rf_importance_model.fit(X_energy, y_energy_log)
        self.is_fitted = True

        importances = {
            name: round(float(imp), 4)
            for name, imp in zip(self.ENERGY_FEATURES, self.rf_importance_model.feature_importances_)
        }

        self.training_report = ModelTrainingReport(
            duration_model_r2=round(dur_r2, 4),
            duration_model_mae_sec=round(dur_mae, 2),
            energy_model_cv_r2_mean=round(float(np.mean(cv_r2)), 4),
            energy_model_cv_r2_std=round(float(np.std(cv_r2)), 4),
            energy_model_cv_mae_joules=round(float(np.mean(cv_mae)), 2),
            energy_model_cv_rmse_joules=round(float(np.mean(cv_rmse)), 2),
            energy_model_cv_mape_pct=round(float(np.mean(cv_mape)), 2),
            training_samples_real=n_real,
            training_samples_augmented=len(X_energy) - n_real,
            feature_importances=importances,
        )
        return self.training_report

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

        if not self.is_fitted:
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

        if new_cpu_util > max_cpu_util_threshold:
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

        if new_ram_util > max_ram_util_threshold:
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

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "TaskEnergyPredictor":
        return joblib.load(Path(path))
