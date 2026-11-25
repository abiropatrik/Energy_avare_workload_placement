r"""
Two-Stage ML Model Trainer for `energy_placement.TaskEnergyPredictor`.

Trains:
1. Stage 1 (`duration_model`): `HistGradientBoostingRegressor` predicting task duration (`expected_duration_sec`)
   from submission & Parquet profile features when duration/MI is unknown at placement time.
2. Stage 2 (`energy_model`): `HistGradientBoostingRegressor` predicting log marginal dynamic energy
   delta ($\Delta E_{\text{dyn}}$ in Joules) across candidate host states and power profiles.

Produces a lightweight runtime `TaskEnergyPredictor` instance (from `energy_placement.placer`)
and saves it to disk via `.save(path)`.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from energy_placement.models import PowerProfile
from energy_placement.placer import TaskEnergyPredictor
from .log_parser import ParsedCloudletRecord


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


class TaskEnergyTrainer:
    """
    Offline trainer that fits Stage-1 (Duration) and Stage-2 (Marginal Energy) models
    from parsed `GoogleSim_log.txt` records and exports a runtime `TaskEnergyPredictor`.
    """

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def fit(
        self,
        cloudlets: Sequence[ParsedCloudletRecord],
        base_power_profile: PowerProfile,
        augment_utilization_states: int = 4,
    ) -> Tuple[TaskEnergyPredictor, ModelTrainingReport]:
        """
        Train both Stage-1 and Stage-2 models and return `(predictor, report)`.
        Uses strict `GroupKFold` grouped by `job_id` where synthetic counterfactual
        augmentation is restricted strictly to training folds and validation metrics
        are computed only on unseen real tasks.
        """
        rng = np.random.default_rng(self.random_state)

        default_cpi = float(np.median([c.cycles_per_instruction for c in cloudlets]))
        default_mai = float(np.median([c.memory_accesses_per_instruction for c in cloudlets]))
        y_dur = np.array([c.exec_time_sec for c in cloudlets], dtype=np.float64)
        default_duration_sec = float(np.median(y_dur))

        duration_model = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=200,
            learning_rate=0.03,
            max_depth=4,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=self.random_state,
        )
        energy_model = HistGradientBoostingRegressor(
            max_iter=180,
            learning_rate=0.05,
            max_depth=5,
            min_samples_leaf=15,
            l2_regularization=2.0,
            max_bins=64,
            random_state=self.random_state,
        )
        rf_importance_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=6,
            random_state=self.random_state,
            n_jobs=-1,
        )

        # Helper instance for consistent feature construction between training and runtime inference
        predictor = TaskEnergyPredictor(
            duration_model=duration_model,
            energy_model=energy_model,
            default_duration_sec=default_duration_sec,
            default_cpi=default_cpi,
            default_mai=default_mai,
        )

        # 1. Stage-1: Duration model training using Parquet metadata
        X_dur = np.array(
            [
                predictor._build_duration_feature_row(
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
        duration_model.fit(X_dur, y_dur)
        dur_preds = duration_model.predict(X_dur)
        dur_r2 = float(r2_score(y_dur, dur_preds))
        dur_mae = float(mean_absolute_error(y_dur, dur_preds))

        # 2. Stage-2: Real task records + GroupKFold(job_id) with train-only augmentation
        X_real_list: List[List[float]] = []
        y_real_list: List[float] = []
        groups_list: List[int] = []

        for c in cloudlets:
            X_real_list.append(
                predictor._build_energy_feature_row(
                    delta_cpu_util=c.delta_cpu_util,
                    duration_sec=c.exec_time_sec,
                    host_current_cpu_util=c.bg_host_cpu_util,
                    host_total_cores=c.host_cores,
                    power_profile=base_power_profile,
                )
            )
            y_real_list.append(max(1e-4, c.marginal_dynamic_energy_joules))
            groups_list.append(int(c.job_id))

        X_real = np.array(X_real_list, dtype=np.float64)
        y_real = np.array(y_real_list, dtype=np.float64)
        groups_real = np.array(groups_list, dtype=np.int64)
        n_real = len(X_real)

        def _augment_indices(indices: Sequence[int], local_rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
            X_aug: List[List[float]] = [X_real_list[i] for i in indices]
            y_aug: List[float] = [y_real_list[i] for i in indices]
            for i in indices:
                c = cloudlets[i]
                for _ in range(augment_utilization_states):
                    cores = int(local_rng.choice([4, 5, 6, 8, 16]))
                    effective_mips = c.cloudlet_len_mi / max(0.1, c.exec_time_sec)
                    du = min(0.85, max(1e-5, effective_mips / (cores * 1000.0)))
                    max_u0 = max(0.01, 0.98 - du)
                    u0 = float(local_rng.uniform(0.0, max_u0))

                    if local_rng.random() < 0.7:
                        pp = base_power_profile
                    else:
                        pp = PowerProfile(
                            p_idle_watts=float(local_rng.uniform(80.0, 150.0)),
                            p_busy_watts=float(local_rng.uniform(180.0, 300.0)),
                            r_exponent=float(local_rng.uniform(1.2, 1.7)),
                            alpha_pue=float(local_rng.uniform(1.0, 12.0)),
                        )

                    p_with = pp.evaluate_power_watts(u0 + du, is_active=True)
                    p_without = pp.evaluate_power_watts(u0, is_active=True)
                    marginal_j = max(1e-4, (p_with - p_without) * c.exec_time_sec)

                    X_aug.append(
                        predictor._build_energy_feature_row(
                            delta_cpu_util=du,
                            duration_sec=c.exec_time_sec,
                            host_current_cpu_util=u0,
                            host_total_cores=cores,
                            power_profile=pp,
                        )
                    )
                    y_aug.append(marginal_j)
            return np.array(X_aug, dtype=np.float64), np.array(y_aug, dtype=np.float64)

        n_unique_groups = len(np.unique(groups_real))
        gkf = GroupKFold(n_splits=min(5, max(2, n_unique_groups)))
        cv_r2, cv_mae, cv_rmse, cv_mape = [], [], [], []
        oof_predictions_joules = np.zeros_like(y_real)

        for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X_real, y_real, groups_real)):
            fold_rng = np.random.default_rng(self.random_state + fold_idx + 1)
            X_tr_fold, y_tr_fold = _augment_indices(train_idx, fold_rng)
            fold_model = HistGradientBoostingRegressor(
                max_iter=180,
                learning_rate=0.05,
                max_depth=5,
                min_samples_leaf=15,
                l2_regularization=2.0,
                max_bins=64,
                random_state=self.random_state,
            )
            fold_model.fit(X_tr_fold, np.log1p(y_tr_fold))
            val_pred_log = fold_model.predict(X_real[val_idx])
            val_pred = np.expm1(np.clip(val_pred_log, 0.0, 30.0))
            val_true = y_real[val_idx]
            oof_predictions_joules[val_idx] = val_pred

            cv_r2.append(r2_score(val_true, val_pred))
            cv_mae.append(mean_absolute_error(val_true, val_pred))
            cv_rmse.append(np.sqrt(mean_squared_error(val_true, val_pred)))
            cv_mape.append(np.mean(np.abs(val_true - val_pred) / np.maximum(1.0, val_true)) * 100.0)

        X_energy_full, y_energy_full = _augment_indices(range(n_real), rng)
        y_energy_full_log = np.log1p(y_energy_full)
        energy_model.fit(X_energy_full, y_energy_full_log)
        rf_importance_model.fit(X_energy_full, y_energy_full_log)
        predictor.is_fitted = True
        predictor.oof_predictions_joules_ = oof_predictions_joules

        importances = {
            name: round(float(imp), 4)
            for name, imp in zip(TaskEnergyPredictor.ENERGY_FEATURES, rf_importance_model.feature_importances_)
        }

        report = ModelTrainingReport(
            duration_model_r2=round(dur_r2, 4),
            duration_model_mae_sec=round(dur_mae, 2),
            energy_model_cv_r2_mean=round(float(np.mean(cv_r2)), 4),
            energy_model_cv_r2_std=round(float(np.std(cv_r2)), 4),
            energy_model_cv_mae_joules=round(float(np.mean(cv_mae)), 2),
            energy_model_cv_rmse_joules=round(float(np.mean(cv_rmse)), 2),
            energy_model_cv_mape_pct=round(float(np.mean(cv_mape)), 2),
            training_samples_real=n_real,
            training_samples_augmented=len(X_energy_full) - n_real,
            feature_importances=importances,
        )
        return predictor, report
