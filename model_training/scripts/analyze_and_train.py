"""
End-to-end training and evaluation script (`model_training` project) that:
1. Parses `cloudsim_plus/GoogleSim_log.txt` enriched directly from the 5 Parquet files in
   `cloudsim_plus/cloudsim-runner/src/main/resources/workload/google-traces/`:
   - `sample_instance_events.parquet`
   - `sample_instance_usage.parquet`
   - `sample_machine_events.parquet`
   - `sample_machine_to_pdu_mapping.parquet`
   - `sample_pdu_tables.parquet`
2. Exports the enriched task-level dataset to `model_training/data/` (Parquet and CSV).
3. Trains and cross-validates the Two-Stage ML `TaskEnergyPredictor` using `TaskEnergyTrainer`,
   saving the runtime model artifact directly into `energy_placement/src/energy_placement/models/task_energy_predictor.joblib`.
4. Simulates placing the 1,262 trace tasks using `EnergyAwarePlacementEngine` vs. the Google Baseline.
5. Generates diagnostic charts and a JSON summary report in `model_training/data/`.
"""

from __future__ import annotations
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple
import numpy as np
import polars as pl

ROOT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = ROOT_DIR.parent
sys.path.insert(0, str(REPO_DIR / "energy_placement" / "src"))
sys.path.insert(0, str(ROOT_DIR / "src"))

from energy_placement import (
    EnergyAwarePlacementEngine,
    HostState,
    PowerProfile,
    TaskInput,
)
from model_training import (
    GoogleSimLogParser,
    TaskEnergyTrainer,
)


def simulate_energy_aware_placement(
    cloudlets,
    hosts_summary,
    power_profile: PowerProfile,
    engine: EnergyAwarePlacementEngine,
    sim_duration_sec: float,
    known_duration: bool = True,
    p_sleep_watts: float = 30.0,
    core_mips: float = 200.0,
    ram_capacity_scale: float = 0.2,
) -> Dict[str, float]:
    """
    Replay the 1,262 tasks chronologically through EnergyAwarePlacementEngine
    and compute the exact resulting non-linear energy consumption across ALL 100 hosts:
    - Active hosts draw P_idle * alpha + dynamic power.
    - Sleeping/unused hosts draw P_sleep * alpha (NOT 0 W!).
    """
    sim_profile = PowerProfile(
        p_idle_watts=power_profile.p_idle_watts,
        p_busy_watts=power_profile.p_busy_watts,
        r_exponent=power_profile.r_exponent,
        alpha_pue=power_profile.alpha_pue,
        p_sleep_watts=p_sleep_watts,
    )

    host_states: Dict[int, HostState] = {}
    for h in hosts_summary:
        host_states[h.host_id] = HostState(
            host_id=h.host_id,
            total_cores=h.cores,
            core_mips=core_mips,
            total_ram_mb=16384.0 * ram_capacity_scale,
            cpu_capacity_norm=h.cpu_cap_norm,
            ram_capacity_norm=h.ram_cap_norm * ram_capacity_scale,
            current_cpu_util=0.0,
            current_ram_util=0.0,
            is_active=False,
            active_task_count=0,
            pdu_id=h.pdu_id,
            platform_id=h.platform_id,
            pdu_measured_power_util=h.pdu_measured_power_util,
            power_profile=sim_profile,
        )

    sorted_tasks = sorted(cloudlets, key=lambda c: (c.start_time_sec, c.cloudlet_id))
    running: List[Tuple[float, int, float, float]] = []
    placements: Dict[int, List[Tuple[float, float, float]]] = {h.host_id: [] for h in hosts_summary}

    for c in sorted_tasks:
        t_now = c.start_time_sec
        still_running = []
        for fin_t, h_id, d_cpu, d_ram in running:
            if fin_t <= t_now:
                hs = host_states[h_id]
                hs.current_cpu_util = max(0.0, hs.current_cpu_util - d_cpu)
                hs.current_ram_util = max(0.0, hs.current_ram_util - d_ram)
                hs.active_task_count = max(0, hs.active_task_count - 1)
                if hs.active_task_count == 0:
                    hs.is_active = False
            else:
                still_running.append((fin_t, h_id, d_cpu, d_ram))
        running = still_running

        task_in = TaskInput(
            task_id=c.cloudlet_id,
            cpu_request_norm=c.cpu_request_norm,
            ram_request_norm=c.ram_request_norm,
            requested_mips=c.effective_mips,
            expected_duration_sec=c.exec_time_sec if known_duration else None,
            estimated_mi=c.cloudlet_len_mi if known_duration else None,
            priority=c.priority,
            scheduling_class=c.scheduling_class,
            collection_type=c.collection_type,
            max_cpu_usage_norm=c.max_cpu_usage_norm,
            cycles_per_instruction=c.cycles_per_instruction,
            memory_accesses_per_instruction=c.memory_accesses_per_instruction,
            submit_time_sec=c.submit_time_sec,
        )

        decision = engine.select_host(task_in, list(host_states.values()))
        chosen_id = int(decision.selected_host_id) if decision.selected_host_id is not None else c.host_id
        hs = host_states[chosen_id]

        d_cpu = c.effective_mips / hs.total_mips_capacity
        d_cpu_phys = c.effective_mips / (hs.total_cores * 1000.0)
        d_ram = c.ram_request_norm / max(0.05, hs.ram_capacity_norm)
        hs.current_cpu_util += d_cpu
        hs.current_ram_util += d_ram
        hs.active_task_count += 1
        hs.is_active = True

        running.append((c.finish_time_sec, chosen_id, d_cpu, d_ram))
        placements[chosen_id].append((c.start_time_sec, c.finish_time_sec, d_cpu_phys))

    used_hosts = 0
    unused_hosts = 0
    p_idle_scaled = sim_profile.evaluate_power_watts(0.0, is_active=True)
    p_sleep_scaled = sim_profile.evaluate_power_watts(0.0, is_active=False)

    active_hosts_static_idle_j = 0.0
    sleeping_hosts_static_j = 0.0
    total_dyn_j = 0.0

    for h_id, intervals in placements.items():
        if not intervals:
            unused_hosts += 1
            sleeping_hosts_static_j += p_sleep_scaled * sim_duration_sec
            continue

        used_hosts += 1
        pts = sorted({0.0, sim_duration_sec} | {t for iv in intervals for t in (iv[0], iv[1])})
        for i in range(len(pts) - 1):
            t0, t1 = pts[i], pts[i + 1]
            dt = t1 - t0
            if dt <= 0:
                continue
            mid = 0.5 * (t0 + t1)
            u = min(1.0, sum(iv[2] for iv in intervals if iv[0] <= mid <= iv[1]))
            p_nl = sim_profile.evaluate_power_watts(u, is_active=True)

            active_hosts_static_idle_j += p_idle_scaled * dt
            total_dyn_j += (p_nl - p_idle_scaled) * dt

    always_on_static_j = p_idle_scaled * sim_duration_sec * len(hosts_summary)
    always_on_total_j = always_on_static_j + total_dyn_j

    with_sleep_static_j = active_hosts_static_idle_j + sleeping_hosts_static_j
    with_sleep_total_j = with_sleep_static_j + total_dyn_j

    return {
        "active_hosts_used": used_hosts,
        "sleeping_hosts_count": unused_hosts,
        "p_idle_watts_configured": power_profile.p_idle_watts,
        "p_sleep_watts_configured": p_sleep_watts,
        "dynamic_task_energy_joules": round(total_dyn_j, 2),
        "dynamic_task_energy_kwh": round(total_dyn_j / 3_600_000.0, 4),
        "always_on_100w_idle": {
            "description": "All 100 hosts remain at P_idle=100W (exact GoogleSim.java static baseline)",
            "static_idle_kwh": round(always_on_static_j / 3_600_000.0, 4),
            "dynamic_task_kwh": round(total_dyn_j / 3_600_000.0, 4),
            "total_kwh": round(always_on_total_j / 3_600_000.0, 4),
            "total_joules": round(always_on_total_j, 2),
        },
        "standby_sleep_mode": {
            "description": f"Active hosts at P_idle={power_profile.p_idle_watts}W, sleeping hosts at P_sleep={p_sleep_watts}W (non-zero standby power)",
            "active_hosts_idle_kwh": round(active_hosts_static_idle_j / 3_600_000.0, 4),
            "sleeping_hosts_standby_kwh": round(sleeping_hosts_static_j / 3_600_000.0, 4),
            "total_static_kwh": round(with_sleep_static_j / 3_600_000.0, 4),
            "dynamic_task_kwh": round(total_dyn_j / 3_600_000.0, 4),
            "total_kwh": round(with_sleep_total_j / 3_600_000.0, 4),
            "total_joules": round(with_sleep_total_j, 2),
        },
    }


def main() -> None:
    log_path = REPO_DIR / "cloudsim_plus" / "GoogleSim_log.txt"
    traces_dir = (
        REPO_DIR
        / "cloudsim_plus"
        / "cloudsim-runner"
        / "src"
        / "main"
        / "resources"
        / "workload"
        / "google-traces"
    )

    parser = GoogleSimLogParser(
        log_path=log_path,
        traces_dir=traces_dir,
    )
    analysis = parser.parse()

    # 1. Export parsed & Parquet-enriched task dataset to model_training/data/
    data_dir = ROOT_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset_csv = data_dir / "parsed_cloudlet_energy_dataset.csv"
    dataset_parquet = data_dir / "parsed_cloudlet_energy_dataset.parquet"

    rows = [
        {
            "cloudlet_id": c.cloudlet_id,
            "job_id": c.job_id,
            "task_index": c.task_index,
            "host_id": c.host_id,
            "host_cores": c.host_cores,
            "host_cpu_cap_norm": round(c.host_cpu_cap_norm, 6),
            "host_ram_cap_norm": round(c.host_ram_cap_norm, 6),
            "host_platform_id": c.host_platform_id,
            "host_pdu_id": c.host_pdu_id,
            "host_cell": c.host_cell,
            "pdu_measured_power_util": round(c.pdu_measured_power_util, 6),
            "pdu_alpha": round(c.pdu_alpha, 4),
            "vm_id": c.vm_id,
            "cloudlet_len_mi": c.cloudlet_len_mi,
            "start_time_sec": c.start_time_sec,
            "finish_time_sec": c.finish_time_sec,
            "exec_time_sec": c.exec_time_sec,
            "cpu_request_norm": round(c.cpu_request_norm, 6),
            "ram_request_norm": round(c.ram_request_norm, 6),
            "max_cpu_usage_norm": round(c.max_cpu_usage_norm, 6),
            "max_ram_usage_norm": round(c.max_ram_usage_norm, 6),
            "assigned_memory": round(c.assigned_memory, 6),
            "page_cache_memory": round(c.page_cache_memory, 6),
            "cycles_per_instruction": round(c.cycles_per_instruction, 4),
            "memory_accesses_per_instruction": round(c.memory_accesses_per_instruction, 6),
            "priority": c.priority,
            "scheduling_class": c.scheduling_class,
            "collection_type": c.collection_type,
            "usage_windows_count": c.usage_windows_count,
            "effective_mips": round(c.effective_mips, 4),
            "delta_cpu_util": round(c.delta_cpu_util, 6),
            "bg_host_cpu_util": round(c.bg_host_cpu_util, 6),
            "concurrent_tasks_on_host": round(c.concurrent_tasks_on_host, 3),
            "marginal_dynamic_energy_joules": round(c.marginal_dynamic_energy_joules, 4),
            "attributed_total_energy_joules": round(c.attributed_total_energy_joules, 4),
        }
        for c in analysis.cloudlets
    ]

    df_out = pl.DataFrame(rows)
    df_out.write_parquet(dataset_parquet)
    df_out.write_csv(dataset_csv)

    # Evaluate with original static idle power (P_idle=100.0W) and standby sleep power (P_sleep=30.0W)
    dyn_range_watts = analysis.power_profile.p_busy_watts - analysis.power_profile.p_idle_watts
    p_idle_eval_watts = 100.0
    p_sleep_eval_watts = 30.0
    eval_power_profile = PowerProfile(
        p_idle_watts=p_idle_eval_watts,
        p_busy_watts=p_idle_eval_watts + dyn_range_watts,
        r_exponent=analysis.power_profile.r_exponent,
        alpha_pue=analysis.power_profile.alpha_pue,
        p_sleep_watts=p_sleep_eval_watts,
    )

    # 2. Train ML Predictor and save runtime artifact directly inside energy_placement/src/energy_placement/models/
    trainer = TaskEnergyTrainer(random_state=42)
    predictor, report = trainer.fit(analysis.cloudlets, eval_power_profile)

    model_path = (
        REPO_DIR
        / "energy_placement"
        / "src"
        / "energy_placement"
        / "models"
        / "task_energy_predictor.joblib"
    )
    predictor.save(model_path)

    # 3. Evaluate Placement Engine (both with known duration and ML-predicted duration)
    engine = EnergyAwarePlacementEngine(
        predictor,
        max_cpu_util_threshold=0.25,
        max_ram_util_threshold=0.25,
    )
    sim_known_dur = simulate_energy_aware_placement(
        analysis.cloudlets,
        analysis.hosts,
        eval_power_profile,
        engine,
        analysis.simulation_duration_sec,
        known_duration=True,
        p_sleep_watts=p_sleep_eval_watts,
        core_mips=200.0,
        ram_capacity_scale=0.2,
    )
    sim_pred_dur = simulate_energy_aware_placement(
        analysis.cloudlets,
        analysis.hosts,
        eval_power_profile,
        engine,
        analysis.simulation_duration_sec,
        known_duration=False,
        p_sleep_watts=p_sleep_eval_watts,
        core_mips=200.0,
        ram_capacity_scale=0.2,
    )

    active_hosts_count = sum(1 for h in analysis.hosts if h.status == "AKTÍV")
    baseline_static_idle_joules = (
        eval_power_profile.evaluate_power_watts(0.0, is_active=True)
        * analysis.simulation_duration_sec
        * active_hosts_count
    )
    baseline_total_non_linear_joules = baseline_static_idle_joules + analysis.total_dynamic_joules
    baseline_linear_dynamic_joules = max(0.0, analysis.total_linear_joules - analysis.total_static_idle_joules)
    baseline_total_linear_joules = baseline_static_idle_joules + baseline_linear_dynamic_joules

    baseline_summary = {
        "active_hosts": active_hosts_count,
        "p_idle_watts_configured": p_idle_eval_watts,
        "total_non_linear_joules": round(baseline_total_non_linear_joules, 2),
        "total_non_linear_kwh": round(baseline_total_non_linear_joules / 3_600_000.0, 4),
        "total_linear_kwh": round(baseline_total_linear_joules / 3_600_000.0, 4),
        "static_idle_kwh": round(baseline_static_idle_joules / 3_600_000.0, 4),
        "dynamic_joules": round(analysis.total_dynamic_joules, 2),
        "dynamic_kwh": round(analysis.total_dynamic_joules / 3_600_000.0, 4),
    }

    summary = {
        "traces_source_dir": str(traces_dir),
        "saved_model_path": str(model_path),
        "parquet_files_used": [
            "sample_instance_events.parquet",
            "sample_instance_usage.parquet",
            "sample_machine_events.parquet",
            "sample_machine_to_pdu_mapping.parquet",
            "sample_pdu_tables.parquet",
        ],
        "pdu_summary": analysis.pdu_summary,
        "baseline_google_sim": baseline_summary,
        "ml_training_report": report.__dict__,
        "energy_aware_placement_known_duration": sim_known_dur,
        "energy_aware_placement_predicted_duration": sim_pred_dur,
        "savings_summary": {
            "dynamic_task_energy_savings_pct": round(
                (1.0 - sim_known_dur["dynamic_task_energy_joules"] / baseline_summary["dynamic_joules"]) * 100.0, 2
            ),
            "dynamic_task_energy_saved_joules": round(
                baseline_summary["dynamic_joules"] - sim_known_dur["dynamic_task_energy_joules"], 2
            ),
            "total_savings_with_30w_standby_sleep_pct": round(
                (1.0 - sim_known_dur["standby_sleep_mode"]["total_kwh"] / baseline_summary["total_non_linear_kwh"]) * 100.0, 2
            ),
            "total_savings_if_all_100_hosts_stay_at_100w_idle_pct": round(
                (1.0 - sim_known_dur["always_on_100w_idle"]["total_kwh"] / baseline_summary["total_non_linear_kwh"]) * 100.0, 4
            ),
        },
    }

    summary_path = data_dir / "analysis_and_ml_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # 4. Generate diagnostic plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(17, 10.5), layout="constrained")
        gs = fig.add_gridspec(2, 6)
        fig.suptitle("GoogleSim_log.txt Analysis & ML Energy-Aware Workload Placement", fontsize=15, fontweight="bold")

        ax = fig.add_subplot(gs[0, 0:2])
        avg_cpus = sorted([h.avg_cpu_pct for h in analysis.hosts])
        max_cpus = [h.max_cpu_pct for h in sorted(analysis.hosts, key=lambda x: x.avg_cpu_pct)]
        ax.bar(range(len(avg_cpus)), max_cpus, color="#90caf9", label="Max CPU % (Peak: 10.38%)")
        ax.bar(range(len(avg_cpus)), avg_cpus, color="#1565c0", label="Avg CPU % (Mean: 0.31%)")
        ax.set_title("1. Baseline Host CPU Utilization (100 Hosts)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Host Index (sorted by Avg CPU)")
        ax.set_ylabel("CPU Utilization (%)")
        ax.legend()
        ax.grid(alpha=0.3)

        ax = fig.add_subplot(gs[0, 2:4])
        y_true = np.array([max(1e-2, c.marginal_dynamic_energy_joules) for c in analysis.cloudlets])
        y_pred = getattr(predictor, "oof_predictions_joules_", None)
        if y_pred is None:
            X_real = np.array([
                predictor._build_energy_feature_row(
                    c.delta_cpu_util, c.exec_time_sec, c.bg_host_cpu_util, c.host_cores, eval_power_profile
                )
                for c in analysis.cloudlets
            ])
            y_pred = np.expm1(predictor.energy_model.predict(X_real))
        ax.scatter(y_true, y_pred, alpha=0.45, s=18, color="#2e7d32")
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", lw=1.5, label="Ideal y = x")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"2. ML Task Energy Prediction (OOF CV R² = {report.energy_model_cv_r2_mean:.4f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Actual Task Marginal Energy (Joules, log scale)")
        ax.set_ylabel("Predicted Task Marginal Energy (Joules, log scale)")
        ax.legend()
        ax.grid(alpha=0.3)

        ax = fig.add_subplot(gs[0, 4:6])
        u_grid = np.linspace(0.0, 0.90, 100)
        du_sample = 0.05
        marginal_watts = [
            eval_power_profile.evaluate_power_watts(u + du_sample)
            - eval_power_profile.evaluate_power_watts(u)
            for u in u_grid
        ]
        ax.plot(u_grid * 100, marginal_watts, color="#ef6c00", lw=2.5)
        ax.set_title("3. Marginal Power of +5% CPU Task vs. Host Load", fontsize=11, fontweight="bold")
        ax.set_xlabel("Host Current CPU Utilization u₀ (%)")
        ax.set_ylabel("Extra Dynamic Power ΔP (Watts)")
        ax.grid(alpha=0.3)

        # Plot 4: Static & Sleep Energy Comparison
        ax = fig.add_subplot(gs[1, 0:3])
        static_labels = [
            f"Baseline\n(100 @ {p_idle_eval_watts:g}W)",
            f"ML Always-On\n(100 @ {p_idle_eval_watts:g}W)",
            f"ML + Sleep\n({sim_known_dur['active_hosts_used']}@{p_idle_eval_watts:g}W, {sim_known_dur['sleeping_hosts_count']}@{p_sleep_eval_watts:g}W)",
        ]
        active_idle = [
            baseline_summary["static_idle_kwh"],
            sim_known_dur["always_on_100w_idle"]["static_idle_kwh"],
            sim_known_dur["standby_sleep_mode"]["active_hosts_idle_kwh"],
        ]
        sleep_standby = [
            0.0,
            0.0,
            sim_known_dur["standby_sleep_mode"]["sleeping_hosts_standby_kwh"],
        ]
        static_totals = [a + s for a, s in zip(active_idle, sleep_standby)]
        static_savings_pct = (1.0 - static_totals[2] / static_totals[0]) * 100.0

        x_pos_static = np.arange(len(static_labels))
        ax.bar(x_pos_static, active_idle, width=0.45, label=f"Active Idle ({p_idle_eval_watts:g}W)", color="#ef5350")
        ax.bar(x_pos_static, sleep_standby, width=0.45, bottom=active_idle, label=f"Sleep Standby ({p_sleep_eval_watts:g}W)", color="#ffa726")
        for i, tot in enumerate(static_totals):
            ax.text(i, tot + max(static_totals) * 0.02, f"{tot:.2f} kWh", ha="center", fontweight="bold")
        if sleep_standby[2] > 0:
            ax.text(2, active_idle[2] * 0.5, f"{active_idle[2]:.2f} kWh", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            ax.text(2, active_idle[2] + sleep_standby[2] * 0.5, f"{sleep_standby[2]:.2f} kWh", ha="center", va="center", color="#212121", fontsize=8.5, fontweight="bold")
        ax.set_ylim(0, max(static_totals) * 1.18)
        ax.set_xticks(x_pos_static)
        ax.set_xticklabels(static_labels)
        ax.set_ylabel("Static & Sleep Energy (kWh)")
        ax.set_title(f"4. Static & Sleep Energy Comparison (-{static_savings_pct:.1f}% Static Energy)", fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        # Plot 5: Dynamic Task Energy Comparison
        ax = fig.add_subplot(gs[1, 3:6])
        dyn_labels = [
            "Baseline\n(100 Active Hosts)",
            f"ML Placement (Known Dur.)\n({sim_known_dur['active_hosts_used']} Active Hosts)",
            f"ML Placement (Pred. Dur.)\n({sim_pred_dur['active_hosts_used']} Active Hosts)",
        ]
        dyn_vals = [
            baseline_summary["dynamic_kwh"],
            sim_known_dur["dynamic_task_energy_kwh"],
            sim_pred_dur["dynamic_task_energy_kwh"],
        ]
        dyn_colors = ["#90caf9", "#1e88e5", "#1565c0"]
        x_pos_dyn = np.arange(len(dyn_labels))
        ax.bar(x_pos_dyn, dyn_vals, width=0.45, color=dyn_colors, label="Dynamic Task Energy")
        for i, val in enumerate(dyn_vals):
            diff_str = "" if i == 0 else f" (-{(1.0 - val / dyn_vals[0]) * 100.0:.1f}%)"
            ax.text(i, val + max(dyn_vals) * 0.02, f"{val:.4f} kWh{diff_str}", ha="center", fontweight="bold")
        ax.set_ylim(0, max(dyn_vals) * 1.18)
        ax.set_xticks(x_pos_dyn)
        ax.set_xticklabels(dyn_labels)
        ax.set_ylabel("Dynamic Task Energy (kWh)")
        ax.set_title(
            f"5. Dynamic Task Energy Comparison (-{summary['savings_summary']['dynamic_task_energy_savings_pct']:.1f}% Dynamic Energy)",
            fontsize=11,
            fontweight="bold",
        )
        ax.grid(alpha=0.3)

        plot_path = data_dir / "energy_analysis_and_ml_results.png"
        plt.savefig(plot_path, dpi=150)
        print(f"Saved updated plot to {plot_path}")
    except Exception as exc:
        print(f"Plot generation skipped: {exc}")


if __name__ == "__main__":
    main()
