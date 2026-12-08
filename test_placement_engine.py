"""Simple example script to test the Energy-Aware Placement Engine."""

from pathlib import Path
import sys

# Make the local `energy_placement` package importable from the parent folder
sys.path.insert(0, str(Path(__file__).resolve().parent / "energy_placement" / "src"))

from energy_placement import EnergyAwarePlacementEngine, HostState, PowerProfile, TaskInput

# 1. Initialize engine (automatically loads the bundled pre-trained ML model)
engine = EnergyAwarePlacementEngine(max_cpu_util_threshold=0.90, max_ram_util_threshold=0.90)
profile = PowerProfile(
    p_idle_watts=100.0,
    p_busy_watts=200.0,
    r_exponent=1.4,
    alpha_pue=5.9694,
    p_sleep_watts=30.0,
)

# 2. Define candidate hosts
hosts = [
    HostState(host_id=1, total_cores=8, current_cpu_util=0.25, is_active=True, power_profile=profile),
    HostState(host_id=2, total_cores=8, current_cpu_util=0.60, is_active=True, power_profile=profile),
    HostState(host_id=3, total_cores=8, current_cpu_util=0.88, is_active=True, power_profile=profile),
    HostState(host_id=4, total_cores=8, current_cpu_util=0.00, is_active=False, power_profile=profile),
]

# 3. Example A: Task with known duration
task_known = TaskInput(
    task_id="task-101",
    cpu_request_norm=0.05,
    ram_request_norm=0.02,
    expected_duration_sec=300.0,
)
decision = engine.select_host(task_known, hosts, include_all_evaluations=True)
print("=== Example 1: Known duration ===")
print(f"Selected host: {decision.selected_host_id} | Marginal energy: {decision.predicted_marginal_energy_joules:.2f} J")
for ev in decision.candidate_evaluations:
    status = f"{ev.predicted_total_marginal_energy_joules:.2f} J" if ev.feasible else f"INFEASIBLE ({ev.infeasibility_reason})"
    print(f"  Host {ev.host_id}: {status}")

# 4. Example B: Task with unknown duration (Stage-1 ML predicts duration)
task_unknown = TaskInput(
    task_id="task-102",
    cpu_request_norm=0.10,
    ram_request_norm=0.05,
    priority=100,
    scheduling_class=2,
)
decision_ml = engine.select_host(task_unknown, hosts, include_all_evaluations=True)
print("\n=== Example 2: Unknown duration (ML-predicted) ===")
print(
    f"Selected host: {decision_ml.selected_host_id} | "
    f"Predicted duration: {decision_ml.predicted_duration_sec:.1f} s | "
    f"Marginal energy: {decision_ml.predicted_marginal_energy_joules:.2f} J"
)
for ev in decision_ml.candidate_evaluations:
    status = f"{ev.predicted_total_marginal_energy_joules:.2f} J" if ev.feasible else f"INFEASIBLE ({ev.infeasibility_reason})"
    print(f"  Host {ev.host_id}: {status}")
