"""
Unit tests for `model_training` (`log_parser.py` and `trainer.py`).
"""

from pathlib import Path
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = ROOT_DIR.parent
sys.path.insert(0, str(REPO_DIR / "energy_placement" / "src"))
sys.path.insert(0, str(ROOT_DIR / "src"))

from model_training import GoogleSimLogParser, TaskEnergyTrainer


class TestModelTraining(unittest.TestCase):
    def test_parse_and_train(self) -> None:
        log_path = REPO_DIR / "cloudsim_plus" / "GoogleSim_log.txt"
        parser = GoogleSimLogParser(log_path=log_path)
        analysis = parser.parse()

        self.assertEqual(len(analysis.cloudlets), 1262)
        self.assertEqual(len(analysis.hosts), 100)

        trainer = TaskEnergyTrainer(random_state=42)
        predictor, report = trainer.fit(
            analysis.cloudlets[:200],
            analysis.power_profile,
            augment_utilization_states=2,
        )
        self.assertTrue(predictor.is_fitted)
        self.assertGreater(report.energy_model_cv_r2_mean, 0.70)


if __name__ == "__main__":
    unittest.main()
