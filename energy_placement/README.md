# `energy_placement` — Reusable ML Energy-Aware Workload Placement Package

A lightweight, simulator- and platform-agnostic Python package focused **exclusively on runtime task placement**:
1. Defines the data contracts ([models.py](src/energy_placement/models.py)) for incoming tasks (`TaskInput`), candidate hosts (`HostState`, `PowerProfile`), and placement outputs (`HostEnergyEvaluation`, `PlacementDecision`).
2. Loads a pre-trained **Two-Stage ML Predictor** (`TaskEnergyPredictor` in [placer.py](src/energy_placement/placer.py)) and selects the optimal host (`EnergyAwarePlacementEngine`) that minimizes marginal energy while respecting CPU and RAM capacity constraints.
3. Exposes a **Python API**, **CLI**, and **HTTP REST Server** ([cli_server.py](src/energy_placement/cli_server.py)) so Java (CloudSim Plus) and other schedulers can consume it without pulling in log-parsing or training dependencies.

> **Note:** Parsing `GoogleSim_log.txt`, enriching from the 5 Parquet trace files, and training the ML models live in the sibling [`../model_training`](../model_training) project.

---

## 1. Package Structure

```text
energy_placement/
├── pyproject.toml                     # Minimal runtime dependencies (numpy, scikit-learn, joblib)
└── src/
    └── energy_placement/
        ├── __init__.py
        ├── models/
        │   └── task_energy_predictor.joblib   # Bundled pre-trained runtime model artifact
        ├── models.py                  # PowerProfile, TaskInput, HostState, PlacementDecision
        ├── placer.py                  # TaskEnergyPredictor (inference) & EnergyAwarePlacementEngine
        └── cli_server.py              # CLI & HTTP REST bridge (predict, place, serve)
```

---

## 2. Python API Usage

```python
from energy_placement import EnergyAwarePlacementEngine, HostState, PowerProfile, TaskInput

# Automatically loads the bundled pre-trained model from src/energy_placement/models/
engine = EnergyAwarePlacementEngine()

task = TaskInput(task_id="task-101", cpu_request_norm=0.05, ram_request_norm=0.02)
hosts = [
    HostState(host_id=1, total_cores=8, current_cpu_util=0.25, is_active=True, power_profile=PowerProfile()),
    HostState(host_id=2, total_cores=8, current_cpu_util=0.00, is_active=False, power_profile=PowerProfile()),
]

decision = engine.select_host(task, hosts)
print(decision.selected_host_id, decision.predicted_marginal_energy_joules)
```

---

## 3. Input Parameters & Data Contracts ([models.py](src/energy_placement/models.py))

### A. `TaskInput` (Incoming Task / VM / Cloudlet)
| Parameter | Type | Required | Source / Description |
| :--- | :--- | :---: | :--- |
| `task_id` | `str \| int` | Yes | Unique task / cloudlet identifier |
| `cpu_request_norm` | `float` | Yes | Normalized CPU request ($0.0 \dots 1.0$) |
| `ram_request_norm` | `float` | No (`0.01`) | Normalized RAM request ($0.0 \dots 1.0$) |
| `requested_mips` | `float \| None` | No | Explicit MIPS demand (overrides `cpu_request_norm` if provided) |
| `expected_duration_sec` | `float \| None` | No | Expected runtime in seconds (if omitted, Stage-1 ML model predicts it) |
| `estimated_mi` | `float \| None` | No | Expected total instruction length in MI |
| `priority` | `int` | No (`0`) | Task priority (`0..450`) |
| `scheduling_class` | `int` | No (`0`) | Latency sensitivity class (`0..3`) |
| `collection_type` | `int` | No (`0`) | `0` = service/production, `1` = batch |
| `max_cpu_usage_norm` | `float \| None` | No | Peak CPU usage from historical profile |
| `cycles_per_instruction` | `float \| None` | No | CPI hardware counter |
| `memory_accesses_per_instruction` | `float \| None` | No | MAI hardware counter |
| `submit_time_sec` | `float` | No (`0.0`) | Task submission timestamp in seconds |

### B. `HostState` (Candidate Physical Machine at Placement Time)
| Parameter | Type | Required | Source / Description |
| :--- | :--- | :---: | :--- |
| `host_id` | `str \| int` | Yes | Physical host identifier |
| `total_cores` | `int` | No (`8`) | Number of CPU cores on the host |
| `core_mips` | `float` | No (`1000.0`) | MIPS capacity per core |
| `total_ram_mb` | `float` | No (`16384.0`) | Total RAM in MB |
| `cpu_capacity_norm` | `float` | No (`1.0`) | Relative CPU capacity |
| `ram_capacity_norm` | `float` | No (`1.0`) | Relative RAM capacity |
| `current_cpu_util` | `float` | Yes | Current CPU utilization $u_0 \in [0.0, 1.0]$ **before** placing the task |
| `current_ram_util` | `float` | No (`0.0`) | Current RAM utilization $\in [0.0, 1.0]$ |
| `is_active` | `bool` | Yes | `True` if host is already powered on; `False` if sleeping/off |
| `active_task_count` | `int` | No (`0`) | Number of tasks/VMs currently running on the host |
| `pdu_id` | `str` | No | PDU identifier |
| `platform_id` | `str` | No | Platform ID |
| `pdu_measured_power_util` | `float` | No (`0.65`) | Historical PDU power utilization |
| `power_profile` | `PowerProfile` | No | `{p_idle_watts, p_busy_watts, r_exponent, alpha_pue, p_sleep_watts}` |
