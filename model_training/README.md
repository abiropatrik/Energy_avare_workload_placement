# `model_training` — `GoogleSim_log.txt` Parser & ML Model Training Pipeline

Offline log-processing, dataset-generation, and model-training project for [`../energy_placement`](../energy_placement).

## Responsibilities
1. **Log & Parquet Enrichment (`log_parser.py`)**:
   - Parses `cloudsim_plus/GoogleSim_log.txt` (power configuration, 1,262 cloudlets, 100 hosts).
   - Enriches cloudlet and host records using the 5 Parquet trace files in `cloudsim_plus/cloudsim-runner/src/main/resources/workload/google-traces/`.
   - Reconstructs exact piecewise-constant host CPU utilization $u(t)$ and per-task marginal dynamic energy labels.
2. **Two-Stage ML Training (`trainer.py`)**:
   - Fits the Stage-1 Duration Regressor and Stage-2 Marginal Energy Regressor.
   - Exports a lightweight runtime `TaskEnergyPredictor` artifact directly into `../energy_placement/src/energy_placement/models/task_energy_predictor.joblib`.
3. **Evaluation & Diagnostics (`scripts/analyze_and_train.py`)**:
   - Exports `data/parsed_cloudlet_energy_dataset.{csv,parquet}`.
   - Evaluates `EnergyAwarePlacementEngine` against the baseline simulation and generates `data/analysis_and_ml_summary.json` and `data/energy_analysis_and_ml_results.png`.
4. **Model & Hyperparameter Benchmark (`scripts/benchmark_models.py`)**:
   - Compares `HistGradientBoostingRegressor`, `RandomForestRegressor`, `ExtraTreesRegressor`, `GradientBoostingRegressor`, `Ridge`, and `MLPRegressor` using 5-fold `KFold` and `GroupKFold` cross-validation across Stage-1 and Stage-2 objectives, saving results to `data/model_benchmark_results.json`.
