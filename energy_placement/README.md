# `energy_placement` — Reusable ML Energy-Aware Workload Placement Component

A standalone, simulator- and platform-agnostic Python package that:
1. Parses CloudSim Plus simulation logs (`GoogleSim_log.txt`) and enriches them directly from the 5 Parquet trace files in `cloudsim_plus/cloudsim-runner/src/main/resources/workload/google-traces/`:
   - `sample_instance_events.parquet` (real `scheduling_class`, `priority`, `resource_request`)
   - `sample_instance_usage.parquet` (`average_usage`, `maximum_usage`, `assigned_memory`, `page_cache_memory`, `cycles_per_instruction`, `memory_accesses_per_instruction`, `collection_type`)
   - `sample_machine_events.parquet` (`capacity.cpus`, `capacity.memory`, `platform_id`, `switch_id`)
   - `sample_machine_to_pdu_mapping.parquet` (`machine_id` $\to$ `pdu`, `cell`)
   - `sample_pdu_tables.parquet` (`measured_power_util`, `production_power_util`, per-PDU $\alpha$ calibration)
2. Trains a **Two-Stage Machine Learning Pipeline** (`TaskEnergyPredictor`) to predict:
   - **Stage 1 (`duration_model`)**: Task execution duration (`expected_duration_sec`) from submission & hardware counter features when duration/MI is unknown at placement time.
   - **Stage 2 (`energy_model`)**: Marginal dynamic energy delta ($\Delta E_{\text{dyn}}$ in Joules) on any candidate host at its current CPU load $u_0$, plus the host wake-up idle penalty ($\Delta E_{\text{wakeup}}$) if the candidate host is currently sleeping.
3. Selects the optimal host (`EnergyAwarePlacementEngine`) that minimizes marginal energy while respecting CPU and RAM capacity constraints.
4. Exposes a **Python API**, **CLI**, and **HTTP REST Server** so Java (CloudSim Plus) and other projects can consume it without tight coupling.

---

## 1. Input Parameters & Data Contracts ([models.py](src/energy_placement/models.py))

### A. `TaskInput` (Incoming Task / VM / Cloudlet)
| Parameter | Type | Required | Source / Description |
| :--- | :--- | :---: | :--- |
| `task_id` | `str \| int` | Yes | Unique task / cloudlet identifier |
| `cpu_request_norm` | `float` | Yes | Normalized CPU request ($0.0 \dots 1.0$) |
| `ram_request_norm` | `float` | No (`0.01`) | Normalized RAM request ($0.0 \dots 1.0$) |
| `requested_mips` | `float \| None` | No | Explicit MIPS demand (overrides `cpu_request_norm` if provided) |
| `expected_duration_sec` | `float \| None` | No | Expected runtime in seconds (if omitted, Stage-1 ML model predicts it) |
| `estimated_mi` | `float \| None` | No | Expected total instruction length in MI |
| `priority` | `int` | No (`0`) | Task priority from `sample_instance_events.parquet` (`0..450`) |
| `scheduling_class` | `int` | No (`0`) | Latency sensitivity class from `sample_instance_events.parquet` (`0..3`) |
| `collection_type` | `int` | No (`0`) | `0` = service/production, `1` = batch (`sample_instance_usage.parquet`) |
| `max_cpu_usage_norm` | `float \| None` | No | Peak CPU usage from `sample_instance_usage.parquet` |
| `cycles_per_instruction` | `float \| None` | No | CPI hardware counter from `sample_instance_usage.parquet` |
| `memory_accesses_per_instruction` | `float \| None` | No | MAI hardware counter from `sample_instance_usage.parquet` |
| `submit_time_sec` | `float` | No (`0.0`) | Task submission timestamp in seconds |

### B. `HostState` (Candidate Physical Machine at Placement Time)
| Parameter | Type | Required | Source / Description |
| :--- | :--- | :---: | :--- |
| `host_id` | `str \| int` | Yes | Physical host identifier |
| `total_cores` | `int` | No (`8`) | Number of CPU cores on the host |
| `core_mips` | `float` | No (`1000.0`) | MIPS capacity per core |
| `total_ram_mb` | `float` | No (`16384.0`) | Total RAM in MB |
| `cpu_capacity_norm` | `float` | No (`1.0`) | Relative CPU capacity from `sample_machine_events.parquet` |
| `ram_capacity_norm` | `float` | No (`1.0`) | Relative RAM capacity from `sample_machine_events.parquet` |
| `current_cpu_util` | `float` | Yes | Current CPU utilization $u_0 \in [0.0, 1.0]$ **before** placing the task |
| `current_ram_util` | `float` | No (`0.0`) | Current RAM utilization $\in [0.0, 1.0]$ |
| `is_active` | `bool` | Yes | `True` if host is already powered on; `False` if sleeping/off |
| `active_task_count` | `int` | No (`0`) | Number of tasks/VMs currently running on the host |
| `pdu_id` | `str` | No | PDU identifier from `sample_machine_to_pdu_mapping.parquet` |
| `platform_id` | `str` | No | Platform ID from `sample_machine_events.parquet` |
| `pdu_measured_power_util` | `float` | No (`0.65`) | Historical PDU power utilization from `sample_pdu_tables.parquet` |
| `power_profile` | `PowerProfile` | No | `{p_idle_watts, p_busy_watts, r_exponent, alpha_pue}` |
