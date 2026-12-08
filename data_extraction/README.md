# `data_extraction` — Google Cluster & Power Data Extraction Pipeline

Data ingestion, filtering, PDU power calibration, and trace formatting module for the project. It processes raw **Google Cluster Data 2019 (Cell A)** and **Google Power Data 2019** files using **Polars** in [`get_data.ipynb`](get_data.ipynb), producing:

1. Filtered **Parquet sample datasets** for downstream ML training and enrichment (`../model_training`).
2. A **PDU-calibrated power model configuration** (`power_model_config.json`).
3. **CloudSim Plus-compatible CSV trace files** (`machine-events-sample.csv`, `task-events-sample.csv`) exported directly to `data/`, `workload/google-traces/`, and `../cloudsim_plus/cloudsim-runner/src/main/resources/workload/google-traces/`.

---

## 1. Directory Structure

```text
data_extraction/
├── README.md
├── get_data.ipynb                         # Main Polars extraction, calibration, and export notebook
├── .venv/                                 # Local Python virtual environment
├── data/
│   ├── cluster_data/                      # Raw Google Cluster Data 2019 (Cell A) shards
│   │   ├── machine_events-000000000000.parquet.gz
│   │   ├── instance_events-000000000000.parquet.gz
│   │   └── instance_usage-000000000000..000000000024.parquet.gz
│   ├── power_data/                        # Raw Google Power Data 2019 PDU telemetry & mapping
│   │   ├── machine_to_pdu_mapping.csv.gz
│   │   ├── cella_pdu6..10.csv.gz          # Cell A PDU measurements (plus Cells B–J)
│   │   └── powerdata.zip
│   ├── sample_machine_events.parquet      # Filtered 100-machine hardware events
│   ├── sample_instance_events.parquet     # Filtered task lifecycle events
│   ├── sample_instance_usage.parquet      # Filtered 2-hour CPU/RAM usage records
│   ├── sample_machine_to_pdu_mapping.parquet # Machine-to-PDU mapping for the 100 machines
│   ├── sample_pdu_tables.parquet          # Filtered Cell A PDU power time-series
│   ├── power_model_config.json            # Calibrated Fan et al. parameters + selected machine IDs
│   ├── machine-events-sample.csv          # CloudSim Plus host trace (100 rows, headerless)
│   └── task-events-sample.csv             # CloudSim Plus task trace (3,786 rows / 1,262 tasks, headerless)
└── workload/google-traces/                # Mirror of CSV traces + power_model_config.json
```

---

## 2. Raw Data Sources

Download the raw shards into `data/cluster_data/` and `data/power_data/` before re-running `get_data.ipynb`:

- **Google Cluster Data 2019 (Documentation)**: [ClusterData2019.md](https://github.com/google/cluster-data/blob/master/ClusterData2019.md)
- **Cluster Trace Shards (Cell A)**: [GCS — `clusterdata_2019_a`](https://console.cloud.google.com/storage/browser/clusterdata_2019_a) (`machine_events`, `instance_events`, `instance_usage` Parquet files)
- **Rack PDU Power Data**: [GCS — `powerdata_2019`](https://console.cloud.google.com/storage/browser/powerdata_2019) (`machine_to_pdu_mapping.csv.gz` and `cella_pdu*.csv.gz`)

---

## 3. Pipeline Walkthrough (`get_data.ipynb`)

The notebook executes the following stages sequentially:

### Step 1 — Time Window & Machine Selection
- Scans `data/cluster_data/instance_usage-*.parquet*` lazily with Polars.
- Defines a **2-hour active window** starting from the minimum `start_time` (`duration_seconds = 7200`, converted to microseconds).
- Selects the **top 100 most active physical machines** (`TARGET_MACHINE_COUNT = 100`) ranked by number of usage records within the window.

### Step 2 — Machine-to-PDU Mapping & PDU Telemetry Filtering
- Filters `data/power_data/machine_to_pdu_mapping.csv.gz` to the 100 selected `machine_id`s and identifies the target Cell A PDUs (`pdu6`–`pdu10`).
- Lazily scans `data/power_data/cella_pdu*.csv.gz` for the same 2-hour window and target PDUs.
- Writes `sample_machine_to_pdu_mapping.parquet` and `sample_pdu_tables.parquet`.

### Step 3 — Cluster Trace Filtering
- Filters `machine_events`, `instance_usage`, and `instance_events` (for all `collection_id`s active on the selected machines) to the 100 machines and 2-hour window.
- Writes `sample_machine_events.parquet`, `sample_instance_usage.parquet`, and `sample_instance_events.parquet`.

### Step 4 — Fan et al. Power Model & PDU $\alpha$ Calibration
- Computes theoretical per-machine power using the Fan et al. non-linear model ($P_{\text{idle}} = 100\text{ W}$, $P_{\text{busy}} = 200\text{ W}$, $r = 1.4$):
  $$P_m(u) = P_{\text{idle}} + (P_{\text{busy}} - P_{\text{idle}}) \cdot (2u - u^r)$$
- Aggregates calculated machine power per `(start_time, pdu)` and joins against cleaned PDU measurements (`bad_measurement_data == 0`, converted to Watts using `PDU_RATED_CAPACITY_WATTS = 12500.0`).
- Computes the calibration ratio $\alpha = P_{\text{measured}} / P_{\text{calculated}}$, filters outliers ($0.1 < \alpha < 10.0$), and takes the mean (**$\alpha \approx 5.9694$**).
- Saves `power_model_config.json` containing `p_idle`, `p_busy`, `r_param`, `alpha`, and `selected_machines`.

### Step 5 — CloudSim Plus Trace Export
Normalizes all timestamps relative to `time_window_start` ($t = 0$) and exports headerless CSV files to `data/`, `workload/google-traces/`, and `../cloudsim_plus/cloudsim-runner/src/main/resources/workload/google-traces/`:

- **`machine-events-sample.csv`** (100 rows — 6 columns):
  `time, machine_id, event_type (0=ADD), platform_id, capacity_cpu, capacity_memory`
- **`task-events-sample.csv`** (3,786 rows = 1,262 tasks × 3 lifecycle events — 13 columns):
  `time_us, missing_info, job_id, task_index, machine_id, event_type (0=SUBMIT, 1=SCHEDULE, 4=FINISH), username ("user_google"), scheduling_class, priority, cpu_req, ram_req, disk_req, constraint`
  - Resource requests (`cpu_req`, `ram_req`) are aggregated from mean 2-hour usage per `(collection_id, instance_index, machine_id)` and clamped to `[0.0005, 0.5]`.

### Step 6 — Exploratory Utilization Analysis
- Computes relative CPU and memory utilization ratios across machine-window measurements, reports the share of low-utilization (`< 15%`) windows (consolidation potential), and saves a distribution histogram (`cpu_utilization_distribution.png`).

---

## 4. Running the Notebook

Activate the local virtual environment (or any Python 3.10+ environment with `polars`, `matplotlib`, and `jupyter`) and run `get_data.ipynb`:

```bash
cd data_extraction
source .venv/bin/activate
jupyter notebook get_data.ipynb
```

Or execute it headlessly:

```bash
cd data_extraction
source .venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace get_data.ipynb
```

> **Note:** After re-generating the `sample_*.parquet` files, copy them into `../cloudsim_plus/cloudsim-runner/src/main/resources/workload/google-traces/` if you intend to re-run `../model_training` on the updated slice.
