"""
Unit tests for the minimal `energy_placement` package (`models.py` and `placer.py`).
"""

from pathlib import Path
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from energy_placement import (
    EnergyAwarePlacementEngine,
    HostState,
    PowerProfile,
    TaskEnergyPredictor,
    TaskInput,
)


class TestEnergyPlacement(unittest.TestCase):
    def setUp(self) -> None:
        self.model_path = TaskEnergyPredictor.DEFAULT_MODEL_PATH

    def test_power_profile_evaluation(self) -> None:
        pp = PowerProfile(p_idle_watts=100.0, p_busy_watts=200.0, r_exponent=1.4, alpha_pue=1.0, p_sleep_watts=25.0)
        self.assertAlmostEqual(pp.evaluate_power_watts(0.0, is_active=True), 100.0)
        self.assertAlmostEqual(pp.evaluate_power_watts(1.0, is_active=True), 200.0)
        self.assertAlmostEqual(pp.evaluate_power_watts(0.5, is_active=False), 25.0)
        self.assertAlmostEqual(pp.evaluate_wakeup_delta_watts(), 75.0)

    def test_select_host_prefers_active_consolidated_host(self) -> None:
        engine = EnergyAwarePlacementEngine(max_cpu_util_threshold=0.90)
        self.assertTrue(engine.predictor.is_fitted)
        self.assertTrue(self.model_path.exists())

        pp = PowerProfile(p_idle_watts=100.0, p_busy_watts=200.0, r_exponent=1.4, alpha_pue=5.9694, p_sleep_watts=30.0)
        task = TaskInput(
            task_id="test-task-1",
            cpu_request_norm=0.04,
            ram_request_norm=0.02,
            expected_duration_sec=120.0,
        )
        hosts = [
            HostState(host_id=10, total_cores=8, current_cpu_util=0.0, is_active=False, power_profile=pp),
            HostState(host_id=20, total_cores=8, current_cpu_util=0.35, is_active=True, power_profile=pp),
            HostState(host_id=30, total_cores=8, current_cpu_util=0.89, is_active=True, power_profile=pp),
        ]

        decision = engine.select_host(task, hosts, include_all_evaluations=True)
        # Host 20 is active and has lower marginal energy than waking Host 10; Host 30 exceeds 0.90 CPU threshold
        self.assertEqual(decision.selected_host_id, 20)
        self.assertFalse(decision.duration_was_predicted)
        eval_by_id = {e.host_id: e for e in decision.candidate_evaluations}
        self.assertFalse(eval_by_id[30].feasible)
        self.assertTrue(eval_by_id[20].feasible)
        self.assertTrue(eval_by_id[10].feasible)
        self.assertLess(
            eval_by_id[20].predicted_total_marginal_energy_joules,
            eval_by_id[10].predicted_total_marginal_energy_joules,
        )


if __name__ == "__main__":
    unittest.main()
