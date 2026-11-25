"""
Log and Parquet Trace Parser for CloudSim Plus GoogleSim_log.txt.

Extracts:
1. Power model configuration (P_idle, P_busy, r, alpha)
2. Finished Cloudlet execution records from GoogleSim_log.txt
3. Host-level summary statistics (active state, average/max CPU, non-linear and linear energy)
4. Direct enrichment from the 5 Parquet files in `workload/google-traces`:
   - `sample_instance_events.parquet` (real scheduling_class, priority, resource_request)
   - `sample_instance_usage.parquet` (average_usage, maximum_usage, assigned_memory, page_cache_memory, CPI, MAI, collection_type)
   - `sample_machine_events.parquet` (cpu/memory capacity, platform_id, switch_id)
   - `sample_machine_to_pdu_mapping.parquet` (machine -> PDU and cell mapping)
   - `sample_pdu_tables.parquet` (measured_power_util, production_power_util, per-PDU alpha calibration)
5. Exact time-series reconstruction of host CPU utilization u(t) to compute per-task
   marginal energy consumption (ground-truth labels for ML training).
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import polars as pl

from energy_placement.models import PowerProfile


@dataclass
class ParsedCloudletRecord:
    job_id: int
    cloudlet_id: int
    task_index: int
    status: str
    dc_id: int
    host_id: int
    host_cores: int
    vm_id: int
    vm_cores: int
    cloudlet_len_mi: int
    finished_len_mi: int
    cloudlet_cores: int
    start_time_sec: float
    finish_time_sec: float
    exec_time_sec: float
    # Enriched from the 5 Parquet files in workload/google-traces:
    cpu_request_norm: float = 0.0
    ram_request_norm: float = 0.01
    max_cpu_usage_norm: float = 0.0
    max_ram_usage_norm: float = 0.0
    assigned_memory: float = 0.0
    page_cache_memory: float = 0.0
    cycles_per_instruction: float = 2.5
    memory_accesses_per_instruction: float = 0.01
    priority: int = 0
    scheduling_class: int = 0
    collection_type: int = 0
    usage_windows_count: int = 1
    submit_time_sec: float = 0.0
    host_cpu_cap_norm: float = 1.0
    host_ram_cap_norm: float = 1.0
    host_platform_id: str = "PLATFORM_1"
    host_pdu_id: str = "pdu_default"
    host_cell: str = "a"
    pdu_measured_power_util: float = 0.65
    pdu_production_power_util: float = 0.60
    pdu_alpha: float = 5.9694
    # Reconstructed host context & energy labels:
    effective_mips: float = 0.0
    delta_cpu_util: float = 0.0
    bg_host_cpu_util: float = 0.0
    concurrent_tasks_on_host: float = 0.0
    marginal_dynamic_energy_joules: float = 0.0
    attributed_total_energy_joules: float = 0.0


@dataclass
class ParsedHostSummary:
    host_id: int
    cores: int
    status: str
    avg_cpu_pct: float
    max_cpu_pct: float
    non_linear_joules: float
    non_linear_kwh: float
    linear_joules: float
    cpu_cap_norm: float = 1.0
    ram_cap_norm: float = 1.0
    platform_id: str = "PLATFORM_1"
    pdu_id: str = "pdu_default"
    cell: str = "a"
    pdu_measured_power_util: float = 0.65
    pdu_alpha: float = 5.9694


@dataclass
class SimulationLogAnalysis:
    power_profile: PowerProfile
    simulation_duration_sec: float
    cloudlets: List[ParsedCloudletRecord]
    hosts: List[ParsedHostSummary]
    total_non_linear_joules: float
    total_linear_joules: float
    total_static_idle_joules: float
    total_dynamic_joules: float
    pdu_summary: Dict[str, Dict[str, float]]


class GoogleSimLogParser:
    """Parser and time-series energy reconstructor for GoogleSim_log.txt + Parquet traces."""

    CONFIG_RE = re.compile(
        r"P_idle=([\d.]+)\s*W,\s*P_busy=([\d.]+)\s*W,\s*r=([\d.]+),\s*alpha=([\d.]+)"
    )
    SIM_FINISH_RE = re.compile(r"Simulation finished at time ([\d.]+)")
    HOST_LINE_RE = re.compile(
        r"Host\s+(\d+)\s+\|\s+Magok:\s+(\d+)\s+\|\s+Állapot:\s+(\S+)\s+\|\s+"
        r"Átl/Max CPU:\s+([\d.]+)%\s+/\s+([\d.]+)%\s+\|\s+"
        r"Nem-lin:\s+([\d,]+\.\d+)\s+J\s+\(([\d.]+)\s+kWh\)\s+\|\s+Lin:\s+([\d,]+\.\d+)\s+J"
    )

    def __init__(
        self,
        log_path: str | Path,
        traces_dir: Optional[str | Path] = None,
        default_core_mips: float = 1000.0,
        reference_max_cores: int = 8,
    ) -> None:
        self.log_path = Path(log_path)
        if traces_dir is not None:
            self.traces_dir = Path(traces_dir)
        else:
            # Automatically locate cloudsim-runner/src/main/resources/workload/google-traces
            repo_root = self.log_path.resolve().parents[1]
            candidate = (
                repo_root
                / "cloudsim_plus"
                / "cloudsim-runner"
                / "src"
                / "main"
                / "resources"
                / "workload"
                / "google-traces"
            )
            self.traces_dir = candidate if candidate.exists() else repo_root / "data_extraction" / "data"
        self.default_core_mips = default_core_mips
        self.reference_max_cores = reference_max_cores

    def parse(self) -> SimulationLogAnalysis:
        power_profile = PowerProfile(100.0, 200.0, 1.4, 5.9694445797003635)
        sim_duration = 7500.46
        cloudlets: List[ParsedCloudletRecord] = []
        hosts: List[ParsedHostSummary] = []

        with open(self.log_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if "[CONFIG]" in line:
                    m = self.CONFIG_RE.search(line)
                    if m:
                        power_profile = PowerProfile(
                            p_idle_watts=float(m.group(1)),
                            p_busy_watts=float(m.group(2)),
                            r_exponent=float(m.group(3)),
                            alpha_pue=float(m.group(4)),
                        )
                elif "Simulation finished at time" in line:
                    m = self.SIM_FINISH_RE.search(line)
                    if m:
                        sim_duration = float(m.group(1))
                elif line.startswith("|") and "SUCCESS" in line:
                    parts = [p.strip() for p in line.strip().split("|")[1:]]
                    if len(parts) >= 14:
                        job_id = int(parts[0])
                        cloudlet_id = int(parts[1])
                        job_str = str(job_id)
                        cid_str = str(cloudlet_id)
                        if cid_str.startswith(job_str) and len(cid_str) > len(job_str):
                            task_idx = int(cid_str[len(job_str):])
                        else:
                            task_idx = 0
                        cloudlets.append(
                            ParsedCloudletRecord(
                                job_id=job_id,
                                cloudlet_id=cloudlet_id,
                                task_index=task_idx,
                                status=parts[2],
                                dc_id=int(parts[3]),
                                host_id=int(parts[4]),
                                host_cores=int(parts[5]),
                                vm_id=int(parts[6]),
                                vm_cores=int(parts[7]),
                                cloudlet_len_mi=int(parts[8]),
                                finished_len_mi=int(parts[9]),
                                cloudlet_cores=int(parts[10]),
                                start_time_sec=float(parts[11]),
                                finish_time_sec=float(parts[12]),
                                exec_time_sec=float(parts[13]),
                            )
                        )
                elif line.startswith("Host "):
                    m = self.HOST_LINE_RE.search(line)
                    if m:
                        hosts.append(
                            ParsedHostSummary(
                                host_id=int(m.group(1)),
                                cores=int(m.group(2)),
                                status=m.group(3),
                                avg_cpu_pct=float(m.group(4)),
                                max_cpu_pct=float(m.group(5)),
                                non_linear_joules=float(m.group(6).replace(",", "")),
                                non_linear_kwh=float(m.group(7)),
                                linear_joules=float(m.group(8).replace(",", "")),
                            )
                        )

        pdu_summary = self._enrich_from_parquet_files(cloudlets, hosts, power_profile)
        self._reconstruct_task_energy(cloudlets, power_profile)

        total_non_lin = sum(h.non_linear_joules for h in hosts)
        total_lin = sum(h.linear_joules for h in hosts)
        active_hosts = sum(1 for h in hosts if h.status == "AKTÍV")
        idle_per_host = power_profile.evaluate_power_watts(0.0, is_active=True) * sim_duration
        total_static_idle = idle_per_host * active_hosts
        total_dynamic = max(0.0, total_non_lin - total_static_idle)

        return SimulationLogAnalysis(
            power_profile=power_profile,
            simulation_duration_sec=sim_duration,
            cloudlets=cloudlets,
            hosts=hosts,
            total_non_linear_joules=total_non_lin,
            total_linear_joules=total_lin,
            total_static_idle_joules=total_static_idle,
            total_dynamic_joules=total_dynamic,
            pdu_summary=pdu_summary,
        )

    def _enrich_from_parquet_files(
        self,
        cloudlets: List[ParsedCloudletRecord],
        hosts: List[ParsedHostSummary],
        power_profile: PowerProfile,
    ) -> Dict[str, Dict[str, float]]:
        """
        Load all 5 Parquet files from `self.traces_dir`:
        1. sample_machine_events.parquet
        2. sample_machine_to_pdu_mapping.parquet
        3. sample_pdu_tables.parquet
        4. sample_instance_usage.parquet
        5. sample_instance_events.parquet
        """
        me_path = self.traces_dir / "sample_machine_events.parquet"
        mpdu_path = self.traces_dir / "sample_machine_to_pdu_mapping.parquet"
        pdu_path = self.traces_dir / "sample_pdu_tables.parquet"
        iu_path = self.traces_dir / "sample_instance_usage.parquet"
        ie_path = self.traces_dir / "sample_instance_events.parquet"

        # 1. Machine hardware capacities & platform_id from sample_machine_events.parquet
        machine_info: Dict[int, Tuple[float, float, str]] = {}
        if me_path.exists():
            me_df = (
                pl.read_parquet(me_path)
                .filter(pl.col("capacity").is_not_null())
                .sort("time")
                .unique(subset=["machine_id"], keep="last")
                .select([
                    pl.col("machine_id"),
                    pl.col("capacity").struct.field("cpus").fill_null(1.0).alias("cpus"),
                    pl.col("capacity").struct.field("memory").fill_null(1.0).alias("mem"),
                    pl.col("platform_id").fill_null("PLATFORM_1").alias("platform_id"),
                ])
            )
            for row in me_df.iter_rows(named=True):
                machine_info[int(row["machine_id"])] = (
                    float(row["cpus"]),
                    float(row["mem"]),
                    str(row["platform_id"]),
                )

        # 2. Machine -> PDU & cell mapping from sample_machine_to_pdu_mapping.parquet
        machine_pdu: Dict[int, Tuple[str, str]] = {}
        if mpdu_path.exists():
            mpdu_df = pl.read_parquet(mpdu_path)
            for row in mpdu_df.iter_rows(named=True):
                machine_pdu[int(row["machine_id"])] = (str(row["pdu"]), str(row["cell"]))

        # 3. PDU power stats & per-PDU alpha calibration from sample_pdu_tables.parquet + sample_instance_usage.parquet
        pdu_summary: Dict[str, Dict[str, float]] = {}
        if pdu_path.exists():
            pdu_df = pl.read_parquet(pdu_path).filter(~pl.col("bad_measurement_data"))
            pdu_agg = pdu_df.group_by("pdu").agg([
                pl.col("measured_power_util").mean().alias("measured_util"),
                pl.col("production_power_util").mean().alias("prod_util"),
            ])
            for row in pdu_agg.iter_rows(named=True):
                pdu_summary[str(row["pdu"])] = {
                    "measured_power_util": float(row["measured_util"]),
                    "production_power_util": float(row["prod_util"]),
                    "pdu_alpha": power_profile.alpha_pue,
                }

            if iu_path.exists() and mpdu_path.exists():
                iu_raw = pl.read_parquet(iu_path)
                mpdu_df = pl.read_parquet(mpdu_path)
                p_idle = power_profile.p_idle_watts
                p_busy = power_profile.p_busy_watts
                r_exp = power_profile.r_exponent

                m_ts = (
                    iu_raw.with_columns(
                        pl.col("average_usage").struct.field("cpus").alias("cpu_u")
                    )
                    .with_columns(
                        pl.when(pl.col("cpu_u") <= 0.0)
                        .then(pl.lit(p_idle))
                        .otherwise(
                            pl.lit(p_idle)
                            + (p_busy - p_idle) * (2.0 * pl.col("cpu_u") - pl.col("cpu_u").pow(r_exp))
                        )
                        .alias("p_inst")
                    )
                    .group_by(["start_time", "machine_id"])
                    .agg(pl.col("p_inst").sum().alias("pm_watts"))
                    .join(mpdu_df.select(["machine_id", "pdu"]), on="machine_id", how="inner")
                    .group_by(["start_time", "pdu"])
                    .agg(pl.col("p_pdu_calc").sum() if "p_pdu_calc" in [] else pl.col("pm_watts").sum().alias("p_pdu_calc"))
                )
                pdu_clean = (
                    pdu_df.rename({"time": "start_time"})
                    .with_columns((pl.col("measured_power_util") * 12500.0).alias("power_watts"))
                )
                comp = (
                    m_ts.join(pdu_clean, on=["start_time", "pdu"], how="inner")
                    .filter(pl.col("p_pdu_calc") > 0)
                    .with_columns((pl.col("power_watts") / pl.col("p_pdu_calc")).alias("alpha"))
                    .filter((pl.col("alpha") > 0.1) & (pl.col("alpha") < 15.0))
                    .group_by("pdu")
                    .agg(pl.col("alpha").mean().alias("pdu_alpha"))
                )
                for row in comp.iter_rows(named=True):
                    p_name = str(row["pdu"])
                    if p_name in pdu_summary:
                        pdu_summary[p_name]["pdu_alpha"] = round(float(row["pdu_alpha"]), 4)

        # Update hosts with Parquet metadata
        for h in hosts:
            if h.host_id in machine_info:
                h.cpu_cap_norm, h.ram_cap_norm, h.platform_id = machine_info[h.host_id]
            if h.host_id in machine_pdu:
                h.pdu_id, h.cell = machine_pdu[h.host_id]
            if h.pdu_id in pdu_summary:
                h.pdu_measured_power_util = pdu_summary[h.pdu_id]["measured_power_util"]
                h.pdu_alpha = pdu_summary[h.pdu_id]["pdu_alpha"]

        # 4. Instance usage metrics from sample_instance_usage.parquet
        usage_map: Dict[Tuple[int, int, int], Dict[str, float]] = {}
        base_time_us = 0
        if iu_path.exists():
            iu_df = pl.read_parquet(iu_path)
            base_time_us = int(iu_df.select(pl.col("start_time").min()).item())
            global_cpi = float(iu_df.select(pl.col("cycles_per_instruction").mean()).item() or 2.5)
            global_mai = float(iu_df.select(pl.col("memory_accesses_per_instruction").mean()).item() or 0.01)

            iu_agg = (
                iu_df.with_columns([
                    pl.col("average_usage").struct.field("cpus").alias("avg_cpus"),
                    pl.col("average_usage").struct.field("memory").alias("avg_mem"),
                    pl.col("maximum_usage").struct.field("cpus").alias("max_cpus"),
                    pl.col("maximum_usage").struct.field("memory").alias("max_mem"),
                ])
                .group_by(["collection_id", "instance_index", "machine_id"])
                .agg([
                    pl.col("start_time").min().alias("start_us"),
                    pl.col("avg_cpus").mean().clip(0.0005, 0.5).alias("cpu_req"),
                    pl.col("avg_mem").mean().clip(0.0005, 0.5).alias("ram_req"),
                    pl.col("max_cpus").max().fill_null(0.0).alias("max_cpu"),
                    pl.col("max_mem").max().fill_null(0.0).alias("max_mem"),
                    pl.col("assigned_memory").mean().fill_null(0.0).alias("assigned_mem"),
                    pl.col("page_cache_memory").mean().fill_null(0.0).alias("page_cache_mem"),
                    pl.col("cycles_per_instruction").mean().fill_null(global_cpi).alias("cpi"),
                    pl.col("memory_accesses_per_instruction").mean().fill_null(global_mai).alias("mai"),
                    pl.col("collection_type").first().fill_null(0).alias("collection_type"),
                    pl.len().alias("windows"),
                ])
            )
            for row in iu_agg.iter_rows(named=True):
                key = (int(row["collection_id"]), int(row["instance_index"]), int(row["machine_id"]))
                usage_map[key] = {
                    "submit_sec": max(0.0, (int(row["start_us"]) - base_time_us) / 1e6),
                    "cpu_req": float(row["cpu_req"]),
                    "ram_req": float(row["ram_req"]),
                    "max_cpu": float(row["max_cpu"]),
                    "max_mem": float(row["max_mem"]),
                    "assigned_mem": float(row["assigned_mem"]),
                    "page_cache_mem": float(row["page_cache_mem"]),
                    "cpi": float(row["cpi"]),
                    "mai": float(row["mai"]),
                    "collection_type": int(row["collection_type"]),
                    "windows": int(row["windows"]),
                }

        # 5. Scheduling class, priority, and resource_request from sample_instance_events.parquet
        ie_inst_map: Dict[Tuple[int, int], Dict[str, Optional[float]]] = {}
        ie_coll_map: Dict[int, Dict[str, Optional[float]]] = {}
        if ie_path.exists():
            ie_df = pl.read_parquet(ie_path).with_columns([
                pl.col("resource_request").struct.field("cpus").alias("req_cpus"),
                pl.col("resource_request").struct.field("memory").alias("req_mem"),
            ])
            inst_agg = ie_df.group_by(["collection_id", "instance_index"]).agg([
                pl.col("scheduling_class").max().alias("sched"),
                pl.col("priority").max().alias("prio"),
                pl.col("req_cpus").drop_nulls().max().alias("req_cpus"),
                pl.col("req_mem").drop_nulls().max().alias("req_mem"),
            ])
            for row in inst_agg.iter_rows(named=True):
                ie_inst_map[(int(row["collection_id"]), int(row["instance_index"]))] = {
                    "sched": int(row["sched"]) if row["sched"] is not None else 0,
                    "prio": int(row["prio"]) if row["prio"] is not None else 0,
                    "req_cpus": float(row["req_cpus"]) if row["req_cpus"] is not None else None,
                    "req_mem": float(row["req_mem"]) if row["req_mem"] is not None else None,
                }

            coll_agg = ie_df.group_by("collection_id").agg([
                pl.col("scheduling_class").max().alias("sched"),
                pl.col("priority").max().alias("prio"),
                pl.col("req_cpus").drop_nulls().mean().alias("req_cpus"),
                pl.col("req_mem").drop_nulls().mean().alias("req_mem"),
            ])
            for row in coll_agg.iter_rows(named=True):
                ie_coll_map[int(row["collection_id"])] = {
                    "sched": int(row["sched"]) if row["sched"] is not None else 0,
                    "prio": int(row["prio"]) if row["prio"] is not None else 0,
                    "req_cpus": float(row["req_cpus"]) if row["req_cpus"] is not None else None,
                    "req_mem": float(row["req_mem"]) if row["req_mem"] is not None else None,
                }

        # Populate all 1,262 cloudlets
        for c in cloudlets:
            c.effective_mips = c.cloudlet_len_mi / max(0.1, c.exec_time_sec)
            host_total_mips = c.host_cores * self.default_core_mips
            c.delta_cpu_util = min(1.0, c.effective_mips / host_total_mips)

            if c.host_id in machine_info:
                c.host_cpu_cap_norm, c.host_ram_cap_norm, c.host_platform_id = machine_info[c.host_id]
            if c.host_id in machine_pdu:
                c.host_pdu_id, c.host_cell = machine_pdu[c.host_id]
            if c.host_pdu_id in pdu_summary:
                c.pdu_measured_power_util = pdu_summary[c.host_pdu_id]["measured_power_util"]
                c.pdu_production_power_util = pdu_summary[c.host_pdu_id]["production_power_util"]
                c.pdu_alpha = pdu_summary[c.host_pdu_id]["pdu_alpha"]

            u_key = (c.job_id, c.task_index, c.host_id)
            if u_key in usage_map:
                um = usage_map[u_key]
                c.cpu_request_norm = um["cpu_req"]
                c.ram_request_norm = um["ram_req"]
                c.max_cpu_usage_norm = um["max_cpu"]
                c.max_ram_usage_norm = um["max_mem"]
                c.assigned_memory = um["assigned_mem"]
                c.page_cache_memory = um["page_cache_mem"]
                c.cycles_per_instruction = um["cpi"]
                c.memory_accesses_per_instruction = um["mai"]
                c.collection_type = um["collection_type"]
                c.usage_windows_count = um["windows"]
                c.submit_time_sec = um["submit_sec"]
            else:
                c.cpu_request_norm = c.effective_mips / (self.reference_max_cores * self.default_core_mips)
                c.max_cpu_usage_norm = c.cpu_request_norm
                c.submit_time_sec = max(0.0, c.start_time_sec - 1.0)

            ie_meta = ie_inst_map.get((c.job_id, c.task_index)) or ie_coll_map.get(c.job_id)
            if ie_meta is not None:
                c.scheduling_class = int(ie_meta["sched"] or 0)
                c.priority = int(ie_meta["prio"] or 0)

        return pdu_summary

    def _reconstruct_task_energy(
        self,
        cloudlets: List[ParsedCloudletRecord],
        power_profile: PowerProfile,
    ) -> None:
        """
        Reconstruct exact piecewise-constant host utilization intervals [t_k, t_{k+1}]
        on each host and compute each task's exact marginal dynamic energy delta:
            Delta E_i = sum_k [ P(u_total(t_k)) - P(u_total(t_k) - delta_u_i) ] * dt_k
        """
        by_host: Dict[int, List[ParsedCloudletRecord]] = {}
        for c in cloudlets:
            by_host.setdefault(c.host_id, []).append(c)

        p_idle = power_profile.evaluate_power_watts(0.0, is_active=True)

        for host_id, host_tasks in by_host.items():
            time_points = sorted(
                {t for c in host_tasks for t in (c.start_time_sec, c.finish_time_sec)}
            )
            if len(time_points) < 2:
                continue

            for c in host_tasks:
                c.marginal_dynamic_energy_joules = 0.0
                c.attributed_total_energy_joules = 0.0
                c.bg_host_cpu_util = 0.0
                c.concurrent_tasks_on_host = 0.0

            for idx in range(len(time_points) - 1):
                t0, t1 = time_points[idx], time_points[idx + 1]
                dt = t1 - t0
                if dt <= 0:
                    continue
                mid = 0.5 * (t0 + t1)
                active = [c for c in host_tasks if c.start_time_sec <= mid <= c.finish_time_sec]
                if not active:
                    continue

                u_total = min(1.0, sum(c.delta_cpu_util for c in active))
                p_total = power_profile.evaluate_power_watts(u_total, is_active=True)
                n_active = len(active)

                for c in active:
                    u_without = max(0.0, u_total - c.delta_cpu_util)
                    p_without = power_profile.evaluate_power_watts(u_without, is_active=True)
                    marginal_watts = p_total - p_without
                    c.marginal_dynamic_energy_joules += marginal_watts * dt
                    c.bg_host_cpu_util += u_without * dt
                    c.concurrent_tasks_on_host += (n_active - 1) * dt
                    c.attributed_total_energy_joules += (marginal_watts + (p_idle / n_active)) * dt

            for c in host_tasks:
                dur = max(0.1, c.exec_time_sec)
                c.bg_host_cpu_util /= dur
                c.concurrent_tasks_on_host /= dur
