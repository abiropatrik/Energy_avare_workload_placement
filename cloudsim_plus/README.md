# `cloudsim_plus` — CloudSim Plus 9.0.0 Datacenter Simulation Module

Discrete-event datacenter simulation module built on **CloudSim Plus 9.0.0-SNAPSHOT** (Java 25 / Maven). It replays a 2-hour, 100-host, 1,262-task workload extracted from **Google Cluster Data 2019** under a PDU-calibrated **Fan et al. non-linear power model**, comparing:

1. **Baseline (`GoogleSim`)** — Original Google trace host placement (all 100 hosts active).
2. **ML Energy-Aware Placement (`GoogleSimML`)** — Live integration with the Python [`../energy_placement`](../energy_placement) Two-Stage ML placement service over HTTP REST, consolidating workloads onto active hosts while keeping unused hosts in 30 W standby sleep mode.

*Reference examples source: [cloudsimplus-examples (Google Traces)](https://github.com/cloudsimplus/cloudsimplus-examples/tree/master/src/main/java/org/cloudsimplus/examples/traces/google)*

---

## 1. Directory Structure

```text
cloudsim_plus/
├── README.md
├── GoogleSim_log.txt                  # Full output log from Baseline (GoogleSim)
├── GoogleSim_ML_log.txt               # Full output log from ML Placement (GoogleSimML)
├── GoogleSim_Comparison.txt           # Side-by-side Baseline vs. ML energy comparison table
├── Simulator_log.txt                  # Earlier prototype simulation log
└── cloudsim-runner/
    ├── pom.xml                        # Maven config (CloudSim Plus 9.0.0-SNAPSHOT, JDK 25, Error Prone, NullAway)
    └── src/main/
        ├── java/com/cloudsimplus/
        │   ├── GoogleSim.java                     # Baseline trace replay simulation
        │   ├── GoogleSimML.java                   # ML-integrated energy-aware simulation
        │   ├── PowerModelGoogleNonLinearTst.java  # Fan et al. non-linear + linear + standby sleep power model
        │   ├── GoogleMachineAndTaskEventsExample1.java # Reference CloudSim Plus Google trace example
        │   ├── Main.java                          # Minimal entry point stub
        │   └── archive_vers/                      # Archived earlier prototypes (Simulator.java, PowerModelGoogleNonLinear.java)
        └── resources/workload/google-traces/
            ├── machine-events-sample.csv          # 100 physical hosts (exported by data_extraction)
            ├── task-events-sample.csv             # 3,786 task events / 1,262 tasks (SUBMIT, SCHEDULE, FINISH)
            ├── power_model_config.json            # Calibrated power model parameters (p_idle, p_busy, r_param, alpha)
            ├── sample_instance_events.parquet     # Enriched trace data (used by model_training)
            ├── sample_instance_usage.parquet
            ├── sample_machine_events.parquet
            ├── sample_machine_to_pdu_mapping.parquet
            └── sample_pdu_tables.parquet
```

---

## 2. Core Java Components

### `GoogleSim.java` (Baseline Simulation)
- Loads power parameters from `workload/google-traces/power_model_config.json`.
- Creates a `DatacenterSimple` with a 1-second scheduling interval (`setSchedulingInterval(1.0)`) and 100 hosts from `machine-events-sample.csv` (up to 8 cores, 16 GB RAM, 1,000 MIPS/core, `VmSchedulerTimeShared`).
- Attaches `PowerModelGoogleNonLinearTst` to each host and samples host power at every `updateCloudletProcessing()` tick.
- Maps each VM/Cloudlet to its **original Google `machine_id`** via `datacenter.getVmPlacementPolicy().setFindHostForVmFunction(reader::findHostForVm)`.
- Keeps VMs alive across the 2-hour trace window (`setVmDestructionDelay(8000.0)`).
- Writes the full cloudlet execution table and per-host non-linear & linear energy report to `cloudsim_plus/GoogleSim_log.txt`.

### `GoogleSimML.java` (ML Energy-Aware Placement Simulation)
1. **Python REST Bridge**: Checks `GET http://127.0.0.1:8765/health`. If the `energy_placement` server is not running, it automatically launches:
   ```bash
   python -m energy_placement.cli_server serve --host 127.0.0.1 --port 8765 --max-cpu 0.25 --max-ram 0.25
   ```
   (using `data_extraction/.venv/bin/python` if present, otherwise `python3`) and cleanly shuts it down when the simulation finishes.
2. **Standby Initialization**: Starts all 100 hosts in standby sleep mode (`host.setActive(false)` at `pSleep = 30.0 W`).
3. **Chronological ML Placement**:
   - Reads `machine-events-sample.csv`, `task-events-sample.csv`, and (if present) enriches task attributes from `model_training/data/parsed_cloudlet_energy_dataset.csv`.
   - Processes all 1,262 tasks in chronological order, tracking live host CPU/RAM utilization and releasing resources as tasks finish.
   - Calls `POST http://127.0.0.1:8765/place` with the incoming task and all candidate host states, then rewrites the trace's `machine_id` column into `cloudsim-runner/target/task-events-ml-placed.csv`.
4. **Wake-on-Placement & Evaluation**: Wakes only the hosts selected by the ML engine (`h.setActive(true)`), runs the full CloudSim Plus simulation, logs results to `cloudsim_plus/GoogleSim_ML_log.txt` (tee'd to console), and prints/saves the Baseline vs. ML comparison table to `cloudsim_plus/GoogleSim_Comparison.txt`.

### `PowerModelGoogleNonLinearTst.java` (Power Model)
Extends `PowerModelHostSimple` to integrate energy continuously over simulation time:

- **Non-linear (Fan et al.) active power**:
  $$P_{\text{non-lin}}(u) = \alpha \cdot \left(P_{\text{idle}} + (P_{\text{busy}} - P_{\text{idle}}) \cdot (2u - u^r)\right)$$
- **Linear reference power** (tracked in parallel for comparison):
  $$P_{\text{lin}}(u) = \alpha \cdot \left(P_{\text{idle}} + (P_{\text{busy}} - P_{\text{idle}}) \cdot u\right)$$
- **Standby sleep power** (when `!host.isActive()`):
  $$P_{\text{standby}} = \alpha \cdot P_{\text{sleep}}$$

Tracks `totalEnergyJoules`, `totalLinearEnergyJoules`, `totalSleepEnergyJoules`, `totalStaticActiveIdleEnergyConsumed`, `totalDynamicEnergyConsumed`, `activeTimeSeconds`, `sleepTimeSeconds`, average active CPU utilization, and peak CPU utilization per host.

---

## 3. Configuration (`power_model_config.json`)

Located at `cloudsim-runner/src/main/resources/workload/google-traces/power_model_config.json` (generated by `data_extraction/get_data.ipynb`):

| Parameter | Value | Description |
| :--- | :---: | :--- |
| `p_idle` | `100.0` W | Base idle power of an active host ($u = 0$) |
| `p_busy` | `200.0` W | Base full-load power of an active host ($u = 1$) |
| `r_param` | `1.4` | Fan et al. non-linearity exponent |
| `alpha` | `5.9694` | PDU-calibrated scaling multiplier |
| `p_sleep` *(in `GoogleSimML`)* | `30.0` W | Base standby power of a sleeping host |

---

## 4. Building & Running

### Prerequisites
- **JDK 25** (`<maven.compiler.release>25</maven.compiler.release>` in `pom.xml`)
- **Apache Maven 3.9+**
- **Python 3.10+** with `energy_placement` runtime dependencies (`numpy`, `scikit-learn`, `joblib`) for `GoogleSimML`

### Compile
```bash
cd cloudsim_plus/cloudsim-runner
mvn compile
```

### Run Baseline (`GoogleSim`)
```bash
mvn exec:java -Dexec.mainClass="com.cloudsimplus.GoogleSim"
```
Output is written to `cloudsim_plus/GoogleSim_log.txt`.

### Run ML-Integrated Simulation (`GoogleSimML`)
```bash
mvn exec:java -Dexec.mainClass="com.cloudsimplus.GoogleSimML"
```
Output is written to `cloudsim_plus/GoogleSim_ML_log.txt` and `cloudsim_plus/GoogleSim_Comparison.txt`.

*(You can also package a standalone uber-JAR via `mvn package`, which creates `target/cloudsimplus-examples-9.0.0-SNAPSHOT-with-dependencies.jar`.)*

---

## 5. Simulation Results Summary

From `GoogleSim_Comparison.txt` (1,262 / 1,262 cloudlets finished with `SUCCESS`):

| Metric | Baseline (`GoogleSim`) | ML Placement (`GoogleSimML`) | Savings |
| :--- | :---: | :---: | :---: |
| **Active / Sleeping Hosts** | 100 active / 0 sleeping | 10 active / 90 sleeping | **-90 active hosts** |
| **Static + Standby Energy (100 W / 30 W)** | 124.3701 kWh | 46.0161 kWh | **-63.00%** |
| **Dynamic Task Energy** | 0.6813 kWh | 0.6232 kWh | **-8.52%** |
| **Total Datacenter Energy** | **125.0514 kWh** | **46.6393 kWh** | **-62.70%** |
