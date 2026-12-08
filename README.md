# Energy-Aware Workload Placement

An end-to-end research and simulation pipeline for **ML-driven, energy-aware workload placement** in cloud datacenters, built on **Google Cluster Data 2019**, **Google Power Data 2019**, **CloudSim Plus 9.0.0**, and a **Two-Stage Machine Learning** placement engine.

By predicting per-task marginal dynamic energy under a calibrated non-linear server power model and consolidating workloads onto fewer active hosts (allowing idle hosts to enter standby sleep mode), the system reduces total datacenter energy consumption by **62.70%** and dynamic task energy by **8.52%** compared to the original Google trace placement baseline.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["1. data_extraction<br/>(Google Cluster + Power Data)"] -->|"CSV traces, Parquet samples,<br/>power_model_config.json"| B["2. cloudsim_plus<br/>(Baseline: GoogleSim)"]
    B -->|"GoogleSim_log.txt"| C["3. model_training<br/>(Log Parser + Two-Stage ML)"]
    A -->|"5 Parquet trace files"| C
    C -->|"task_energy_predictor.joblib"| D["4. energy_placement<br/>(Python API / CLI / REST)"]
    D -->|"POST /place (HTTP :8765)"| E["5. cloudsim_plus<br/>(ML Placement: GoogleSimML)"]
```

1. **Data Extraction ([`data_extraction/`](data_extraction/README.md))** — Filters a 2-hour active window of the top 100 machines from Google Cluster Data 2019 (Cell A), calibrates the Fan et al. power model against real rack PDU measurements (`alpha ≈ 5.9694`), and exports CloudSim Plus-compatible traces and Parquet samples.
2. **Baseline Simulation ([`cloudsim_plus/`](cloudsim_plus/README.md))** — Replays the 100 hosts and 1,262 tasks in CloudSim Plus 9.0.0 (`GoogleSim`) using the original Google machine assignments and logs per-task execution and host energy to `GoogleSim_log.txt`.
3. **Offline Dataset Enrichment & ML Training ([`model_training/`](model_training/README.md))** — Parses `GoogleSim_log.txt`, enriches records with the 5 Parquet trace files, reconstructs exact host utilization timelines $u(t)$ and marginal dynamic energy labels, benchmarks candidate regressors, and exports a lightweight Two-Stage ML artifact (`task_energy_predictor.joblib`).
4. **Runtime Placement Engine ([`energy_placement/`](energy_placement/README.md))** — Simulator-agnostic Python package exposing a Python API, CLI, and HTTP REST service (`POST /place`) that selects the feasible host minimizing marginal energy.
5. **ML-Integrated Simulation ([`cloudsim_plus/`](cloudsim_plus/README.md))** — Runs `GoogleSimML`, which bridges CloudSim Plus to the Python REST server, places tasks chronologically, places unused hosts in 30 W standby sleep mode, and compares energy usage directly against the baseline.

---

## Repository Structure

| Path | Description | Documentation |
| :--- | :--- | :--- |
| `data_extraction/` | Jupyter notebook (`get_data.ipynb`) for trace filtering, PDU calibration, and CSV/Parquet export | [data_extraction/README.md](data_extraction/README.md) |
| `cloudsim_plus/` | Maven/Java 25 CloudSim Plus 9.0.0 simulator (`GoogleSim`, `GoogleSimML`, `PowerModelGoogleNonLinearTst`) and simulation logs | [cloudsim_plus/README.md](cloudsim_plus/README.md) |
| `model_training/` | Log parser, Parquet enricher, Two-Stage ML trainer, evaluation scripts, and model benchmarks | [model_training/README.md](model_training/README.md) |
| `energy_placement/` | Reusable runtime ML placement package (Python API, CLI, HTTP REST server) with bundled `.joblib` model | [energy_placement/README.md](energy_placement/README.md) |
| `test_placement_engine.py` | Quick standalone smoke test demonstrating `EnergyAwarePlacementEngine` with known and ML-predicted task durations | — |

---

## Power Model

Host power consumption is modeled using the **Fan et al. non-linear server power curve**, scaled by a PDU calibration multiplier $\alpha$:

$$
P(u) = \alpha \cdot \left[ P_{\text{idle}} + (P_{\text{busy}} - P_{\text{idle}}) \cdot (2u - u^r) \right]
$$

- **$P_{\text{idle}} = 100.0\text{ W}$**, **$P_{\text{busy}} = 200.0\text{ W}$**, **$r = 1.4$**
- **$\alpha = 5.9694$** (calibrated against Google Cell A rack PDU telemetry)
- **$P_{\text{sleep}} = 30.0\text{ W}$** (standby power for consolidated, sleeping hosts, scaled by $\alpha$)

Because the curve is concave ($r = 1.4$), the marginal dynamic power $\frac{dP}{du}$ decreases as host utilization $u$ increases—meaning consolidating tasks onto already-active hosts saves both **static idle energy** (via standby sleep) and **dynamic task energy**.

---

## Key Results

### CloudSim Plus Simulation: Baseline vs. ML Placement (100 Hosts, 1,262 Tasks, 2-Hour Window)

| Metric | Baseline (`GoogleSim`) | ML Placement (`GoogleSimML`) | Savings |
| :--- | :---: | :---: | :---: |
| **Active / Sleeping Hosts** | 100 active / 0 sleeping | 10 active / 90 sleeping | **-90 active hosts** |
| **Static + Standby Energy (100 W / 30 W)** | 124.3701 kWh | 46.0161 kWh | **-63.00%** |
| **Dynamic Task Energy** | 0.6813 kWh | 0.6232 kWh | **-8.52%** |
| **Total Datacenter Energy** | **125.0514 kWh** | **46.6393 kWh** | **-62.70%** |

*(Full comparison table saved in [`cloudsim_plus/GoogleSim_Comparison.txt`](cloudsim_plus/GoogleSim_Comparison.txt); ML cross-validation achieves $R^2 = 0.9154 \pm 0.0794$ and $\text{MAPE} = 6.87\%$ on Stage-2 marginal energy prediction—see [`model_training/data/analysis_and_ml_summary.json`](model_training/data/analysis_and_ml_summary.json).)*

---

## Quick Start

### Prerequisites
- **Python 3.10+** (with `numpy`, `scikit-learn`, `joblib`, `polars`, `matplotlib`)
- **Java 25 (JDK 25)** and **Apache Maven 3.9+** (for `cloudsim_plus/cloudsim-runner`)

### 1. Test the Placement Engine (Python)
```bash
python3 test_placement_engine.py
```

### 2. Run the Placement REST Server (Optional — `GoogleSimML` auto-starts it if not running)
```bash
PYTHONPATH=energy_placement/src python3 -m energy_placement.cli_server serve --host 127.0.0.1 --port 8765
```

### 3. Run the CloudSim Plus Simulations (Java)
```bash
cd cloudsim_plus/cloudsim-runner
mvn compile

# Baseline (original Google trace host placement)
mvn exec:java -Dexec.mainClass="com.cloudsimplus.GoogleSim"

# ML Energy-Aware Placement (calls Python REST bridge on :8765)
mvn exec:java -Dexec.mainClass="com.cloudsimplus.GoogleSimML"
```

### 4. Re-train or Benchmark ML Models
```bash
cd model_training
PYTHONPATH=src:../energy_placement/src python3 scripts/analyze_and_train.py
PYTHONPATH=src:../energy_placement/src python3 scripts/benchmark_models.py
```

---

## Data Sources

- **Google Cluster Data 2019 (Documentation)**: [google/cluster-data — ClusterData2019.md](https://github.com/google/cluster-data/blob/master/ClusterData2019.md)
- **Google Cluster Data 2019 (Cell A GCS Bucket)**: [clusterdata_2019_a](https://console.cloud.google.com/storage/browser/clusterdata_2019_a)
- **Google Power Data 2019 (GCS Bucket)**: [powerdata_2019](https://console.cloud.google.com/storage/browser/powerdata_2019)
