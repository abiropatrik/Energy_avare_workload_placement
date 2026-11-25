"""
Model & Hyperparameter Benchmark Script for `model_training`.

Compares candidate regression families and hyperparameter configurations for:
1. Stage 1 (`duration_model`): Predicting task execution duration (`exec_time_sec`)
   from submission & Parquet profile features using 5-fold cross-validation,
   comparing L1 (`absolute_error`), `log1p`, and L2 (`squared_error`) objectives.
2. Stage 2 (`energy_model`): Predicting log marginal dynamic energy (`log1p(Delta E_dyn)`)
   across real and counterfactual consolidation host states using both 5-fold `KFold`
   and 5-fold `GroupKFold` (grouped by cloudlet so augmented states never leak across folds).

Candidate families evaluated:
- `HistGradientBoostingRegressor`
- `RandomForestRegressor`
- `ExtraTreesRegressor`
- `GradientBoostingRegressor`
- `Ridge` and `PolynomialFeatures + Ridge`
- `MLPRegressor`

Saves structured benchmark results to `model_training/data/model_benchmark_results.json`.
"""

from __future__ import annotations
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = ROOT_DIR.parent
sys.path.insert(0, str(REPO_DIR / "energy_placement" / "src"))
sys.path.insert(0, str(ROOT_DIR / "src"))

from energy_placement.models import PowerProfile
from energy_placement.placer import TaskEnergyPredictor
from model_training.log_parser import GoogleSimLogParser


def build_datasets(
    random_state: int = 42,
    augment_utilization_states: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Parse `GoogleSim_log.txt` + Parquet traces and construct the exact Stage-1 (Duration)
    and Stage-2 (Marginal Dynamic Energy) feature matrices used by `TaskEnergyTrainer`.
    """
    log_path = REPO_DIR / "cloudsim_plus" / "GoogleSim_log.txt"
    parser = GoogleSimLogParser(log_path=log_path)
    analysis = parser.parse()
    cloudlets = analysis.cloudlets
    base_power_profile = analysis.power_profile

    rng = np.random.default_rng(random_state)
    default_cpi = float(np.median([c.cycles_per_instruction for c in cloudlets]))
    default_mai = float(np.median([c.memory_accesses_per_instruction for c in cloudlets]))
    y_dur = np.array([c.exec_time_sec for c in cloudlets], dtype=np.float64)
    default_duration_sec = float(np.median(y_dur))

    helper = TaskEnergyPredictor(
        default_duration_sec=default_duration_sec,
        default_cpi=default_cpi,
        default_mai=default_mai,
    )

    X_dur = np.array(
        [
            helper._build_duration_feature_row(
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

    X_energy_list: List[List[float]] = []
    y_energy_list: List[float] = []
    groups_list: List[int] = []

    for idx, c in enumerate(cloudlets):
        X_energy_list.append(
            helper._build_energy_feature_row(
                delta_cpu_util=c.delta_cpu_util,
                duration_sec=c.exec_time_sec,
                host_current_cpu_util=c.bg_host_cpu_util,
                host_total_cores=c.host_cores,
                power_profile=base_power_profile,
            )
        )
        y_energy_list.append(max(1e-4, c.marginal_dynamic_energy_joules))
        groups_list.append(idx)

    for idx, c in enumerate(cloudlets):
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
                helper._build_energy_feature_row(
                    delta_cpu_util=du,
                    duration_sec=c.exec_time_sec,
                    host_current_cpu_util=u0,
                    host_total_cores=cores,
                    power_profile=pp,
                )
            )
            y_energy_list.append(marginal_j)
            groups_list.append(idx)

    X_energy = np.array(X_energy_list, dtype=np.float64)
    y_energy = np.array(y_energy_list, dtype=np.float64)
    groups = np.array(groups_list, dtype=np.int64)
    return X_dur, y_dur, X_energy, y_energy, groups


def evaluate_duration_models(X_dur: np.ndarray, y_dur: np.ndarray) -> List[Dict[str, Any]]:
    """
    Evaluate Stage-1 duration models using 5-fold cross-validation across L1, log1p, and L2 objectives.
    """
    candidates: List[Tuple[str, Any, bool]] = [
        (
            "HistGBR (L1 loss, iter=200, lr=0.03, depth=4, leaf=20, l2=1.0) [SELECTED]",
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=200,
                learning_rate=0.03,
                max_depth=4,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=42,
            ),
            False,
        ),
        (
            "RandomForest (L1 loss, n=200, depth=6, leaf=10)",
            RandomForestRegressor(
                criterion="absolute_error",
                n_estimators=200,
                max_depth=6,
                min_samples_leaf=10,
                random_state=42,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "GradientBoosting (L1 loss, n=200, lr=0.03, depth=3, leaf=15)",
            GradientBoostingRegressor(
                loss="absolute_error",
                n_estimators=200,
                learning_rate=0.03,
                max_depth=3,
                min_samples_leaf=15,
                random_state=42,
            ),
            False,
        ),
        (
            "ExtraTrees (L1 loss, n=200, depth=6, leaf=10)",
            ExtraTreesRegressor(
                criterion="absolute_error",
                n_estimators=200,
                max_depth=6,
                min_samples_leaf=10,
                random_state=42,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "HistGBR (log1p target, iter=200, lr=0.03, depth=4, leaf=20, l2=1.0)",
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.03,
                max_depth=4,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=42,
            ),
            True,
        ),
        (
            "HistGBR (L2 loss, iter=150, lr=0.03, depth=4, leaf=15, l2=1.0)",
            HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.03,
                max_depth=4,
                min_samples_leaf=15,
                l2_regularization=1.0,
                random_state=42,
            ),
            False,
        ),
        (
            "HistGBR (baseline L2: iter=250, lr=0.05, depth=6)",
            HistGradientBoostingRegressor(
                max_iter=250,
                learning_rate=0.05,
                max_depth=6,
                random_state=42,
            ),
            False,
        ),
        (
            "HistGBR (L2 loss, iter=300, lr=0.05, depth=8, leaf=10, l2=0.1)",
            HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_depth=8,
                min_samples_leaf=10,
                l2_regularization=0.1,
                random_state=42,
            ),
            False,
        ),
        (
            "RandomForest (L2 loss, n=200, depth=8, leaf=5)",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "RandomForest (L2 loss, n=300, depth=12, leaf=2)",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "ExtraTrees (L2 loss, n=200, depth=10, leaf=4)",
            ExtraTreesRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=4,
                random_state=42,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "GradientBoosting (L2 loss, n=200, lr=0.05, depth=4, sub=0.8)",
            GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                random_state=42,
            ),
            False,
        ),
        (
            "Ridge (alpha=10.0)",
            make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            False,
        ),
        (
            "Poly2 + Ridge (alpha=100.0)",
            make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=100.0)),
            False,
        ),
        (
            "MLP (hidden=(128, 64), alpha=1.0)",
            make_pipeline(
                StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1.0, max_iter=500, random_state=42),
            ),
            False,
        ),
    ]

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    results: List[Dict[str, Any]] = []

    print("=== STAGE 1: DURATION MODEL BENCHMARK (5-Fold CV on 1,262 tasks) ===")
    print(
        f"{'Model & Parameters':<74} | {'CV MAE (s)':>10} | {'CV RMSE (s)':>11} | "
        f"{'CV R2':>8} | {'Train R2':>8} | {'Time (s)':>8}"
    )
    print("-" * 134)

    for name, model, use_log_target in candidates:
        t0 = time.perf_counter()
        cv_r2, cv_mae, cv_rmse = [], [], []
        for tr, va in kf.split(X_dur):
            m = clone(model)
            if use_log_target:
                m.fit(X_dur[tr], np.log1p(y_dur[tr]))
                p = np.expm1(m.predict(X_dur[va]))
            else:
                m.fit(X_dur[tr], y_dur[tr])
                p = m.predict(X_dur[va])
            p = np.maximum(1.0, p)
            cv_r2.append(r2_score(y_dur[va], p))
            cv_mae.append(mean_absolute_error(y_dur[va], p))
            cv_rmse.append(np.sqrt(mean_squared_error(y_dur[va], p)))

        m_full = clone(model)
        if use_log_target:
            m_full.fit(X_dur, np.log1p(y_dur))
            p_full = np.expm1(m_full.predict(X_dur))
        else:
            m_full.fit(X_dur, y_dur)
            p_full = m_full.predict(X_dur)
        tr_r2 = float(r2_score(y_dur, np.maximum(1.0, p_full)))
        dt = time.perf_counter() - t0

        row = {
            "model": name,
            "cv_mae_sec": round(float(np.mean(cv_mae)), 2),
            "cv_rmse_sec": round(float(np.mean(cv_rmse)), 2),
            "cv_r2": round(float(np.mean(cv_r2)), 4),
            "train_r2": round(tr_r2, 4),
            "fit_time_sec": round(dt, 2),
        }
        results.append(row)
        print(
            f"{name:<74} | {row['cv_mae_sec']:>10.2f} | {row['cv_rmse_sec']:>11.2f} | "
            f"{row['cv_r2']:>8.4f} | {row['train_r2']:>8.4f} | {row['fit_time_sec']:>8.2f}"
        )

    return results


def evaluate_energy_models(
    X_energy: np.ndarray,
    y_energy: np.ndarray,
    groups: np.ndarray,
) -> List[Dict[str, Any]]:
    """
    Evaluate Stage-2 marginal dynamic energy models using both 5-fold KFold
    and 5-fold GroupKFold (grouped by cloudlet index).
    """
    y_log = np.log1p(y_energy)
    candidates: List[Tuple[str, Any]] = [
        (
            "HistGBR (iter=500, lr=0.05, depth=10, leaf=5, l2=1e-3) [SELECTED]",
            HistGradientBoostingRegressor(
                max_iter=500,
                learning_rate=0.05,
                max_depth=10,
                min_samples_leaf=5,
                l2_regularization=1e-3,
                random_state=42,
            ),
        ),
        (
            "HistGBR (iter=600, lr=0.04, depth=12, leaf=5, l2=1e-4)",
            HistGradientBoostingRegressor(
                max_iter=600,
                learning_rate=0.04,
                max_depth=12,
                min_samples_leaf=5,
                l2_regularization=1e-4,
                random_state=42,
            ),
        ),
        (
            "HistGBR (baseline: iter=350, lr=0.05, depth=8, leaf=10, l2=1e-3)",
            HistGradientBoostingRegressor(
                max_iter=350,
                learning_rate=0.05,
                max_depth=8,
                min_samples_leaf=10,
                l2_regularization=1e-3,
                random_state=42,
            ),
        ),
        (
            "GradientBoosting (n=300, lr=0.05, depth=6, sub=0.8)",
            GradientBoostingRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                random_state=42,
            ),
        ),
        (
            "GradientBoosting (n=500, lr=0.05, depth=7, sub=0.85)",
            GradientBoostingRegressor(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=7,
                subsample=0.85,
                random_state=42,
            ),
        ),
        (
            "ExtraTrees (n=300, depth=None, leaf=1)",
            ExtraTreesRegressor(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=1,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "ExtraTrees (n=200, depth=16, leaf=2)",
            ExtraTreesRegressor(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "RandomForest (n=300, depth=None, leaf=1)",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=1,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "RandomForest (n=200, depth=14, leaf=2)",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=14,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "MLP (hidden=(128, 64), alpha=1e-3)",
            make_pipeline(
                StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=400, random_state=42),
            ),
        ),
        (
            "Poly2 + Ridge (alpha=1.0)",
            make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0)),
        ),
        (
            "Ridge (alpha=1.0)",
            make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        ),
    ]

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    gkf = GroupKFold(n_splits=5)
    results: List[Dict[str, Any]] = []

    print("\n=== STAGE 2: ENERGY MODEL BENCHMARK (5-Fold KFold & GroupKFold on 11,358 rows) ===")
    print(
        f"{'Model & Parameters':<68} | {'KFold R2':>8} | {'MAE (J)':>8} | "
        f"{'RMSE (J)':>9} | {'MAPE %':>7} | {'GrpKF R2':>8} | {'Time (s)':>8}"
    )
    print("-" * 133)

    for name, model in candidates:
        t0 = time.perf_counter()
        cv_r2, cv_mae, cv_rmse, cv_mape = [], [], [], []
        for tr, va in kf.split(X_energy):
            m = clone(model)
            m.fit(X_energy[tr], y_log[tr])
            p_log = m.predict(X_energy[va])
            p = np.expm1(np.clip(p_log, 0.0, 30.0))
            vt = y_energy[va]
            cv_r2.append(r2_score(vt, p))
            cv_mae.append(mean_absolute_error(vt, p))
            cv_rmse.append(np.sqrt(mean_squared_error(vt, p)))
            cv_mape.append(np.mean(np.abs(vt - p) / np.maximum(1.0, vt)) * 100.0)

        g_r2 = []
        for tr, va in gkf.split(X_energy, y_log, groups):
            m = clone(model)
            m.fit(X_energy[tr], y_log[tr])
            p_log = m.predict(X_energy[va])
            p = np.expm1(np.clip(p_log, 0.0, 30.0))
            g_r2.append(r2_score(y_energy[va], p))

        dt = time.perf_counter() - t0
        row = {
            "model": name,
            "kfold_r2": round(float(np.mean(cv_r2)), 4),
            "kfold_mae_joules": round(float(np.mean(cv_mae)), 2),
            "kfold_rmse_joules": round(float(np.mean(cv_rmse)), 2),
            "kfold_mape_pct": round(float(np.mean(cv_mape)), 2),
            "group_kfold_r2": round(float(np.mean(g_r2)), 4),
            "fit_time_sec": round(dt, 2),
        }
        results.append(row)
        print(
            f"{name:<68} | {row['kfold_r2']:>8.4f} | {row['kfold_mae_joules']:>8.2f} | "
            f"{row['kfold_rmse_joules']:>9.2f} | {row['kfold_mape_pct']:>6.2f}% | "
            f"{row['group_kfold_r2']:>8.4f} | {row['fit_time_sec']:>8.2f}"
        )

    return results


def main() -> None:
    X_dur, y_dur, X_energy, y_energy, groups = build_datasets()
    stage1_results = evaluate_duration_models(X_dur, y_dur)
    stage2_results = evaluate_energy_models(X_energy, y_energy, groups)

    out_dir = ROOT_DIR / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "model_benchmark_results.json"
    summary = {
        "selected_models": {
            "stage1_duration_model": "HistGradientBoostingRegressor(loss='absolute_error', max_iter=200, learning_rate=0.03, max_depth=4, min_samples_leaf=20, l2_regularization=1.0)",
            "stage2_energy_model": "HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_depth=10, min_samples_leaf=5, l2_regularization=1e-3)",
        },
        "stage1_duration_benchmark": stage1_results,
        "stage2_energy_benchmark": stage2_results,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
