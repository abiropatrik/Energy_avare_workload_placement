"""
CLI and Lightweight REST Server for Cross-Language Integration (Java CloudSim Plus / Python / etc.).

Provides:
1. `energy-placement train`: Parse GoogleSim_log.txt + Parquet files in `workload/google-traces`, train the ML model, and save artifacts.
2. `energy-placement predict`: Predict energy for a single (TaskInput, HostState) JSON payload.
3. `energy-placement place`: Select the best host for a TaskInput across candidate HostStates.
4. `energy-placement serve`: Run a fast zero-dependency HTTP JSON API server on localhost
   so Java (`HttpClient`) or other services can request energy predictions or host placements.
"""

from __future__ import annotations
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
from typing import Any, Dict

from .log_parser import GoogleSimLogParser
from .models import HostState, TaskInput
from .placer import EnergyAwarePlacementEngine
from .predictor import TaskEnergyPredictor


class PlacementRequestHandler(BaseHTTPRequestHandler):
    engine: EnergyAwarePlacementEngine = None  # type: ignore

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "model_loaded": self.engine.predictor.is_fitted})
        else:
            self._send_json(404, {"error": f"Unknown endpoint {self.path}"})

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            data = json.loads(raw) if raw else {}

            if self.path == "/predict":
                task = TaskInput.from_dict(data["task"])
                host = HostState.from_dict(data["host"])
                res = self.engine.predictor.evaluate_task_on_host(
                    task,
                    host,
                    max_cpu_util_threshold=self.engine.max_cpu_util_threshold,
                    max_ram_util_threshold=self.engine.max_ram_util_threshold,
                )
                self._send_json(200, res.to_dict())

            elif self.path == "/place":
                task = TaskInput.from_dict(data["task"])
                hosts = [HostState.from_dict(h) for h in data["candidate_hosts"]]
                include_all = bool(data.get("include_all_evaluations", False))
                decision = self.engine.select_host(task, hosts, include_all_evaluations=include_all)
                self._send_json(200, decision.to_dict())

            else:
                self._send_json(404, {"error": f"Unknown endpoint {self.path}"})
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Energy-Aware Workload Placement CLI & Server")
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="Parse GoogleSim_log.txt + Parquet traces and train the ML predictor")
    p_train.add_argument("--log", required=True, help="Path to GoogleSim_log.txt")
    p_train.add_argument(
        "--traces-dir",
        default=None,
        help="Path to directory containing the 5 Parquet files (defaults to cloudsim-runner/src/main/resources/workload/google-traces)",
    )
    p_train.add_argument("--out", default="models/task_energy_predictor.joblib", help="Output model path")

    # predict
    p_pred = sub.add_parser("predict", help="Predict marginal energy for a JSON task+host input")
    p_pred.add_argument("--model", required=True, help="Path to trained .joblib model")
    p_pred.add_argument("--json", required=True, help="JSON string or @filepath with {'task': ..., 'host': ...}")

    # place
    p_place = sub.add_parser("place", help="Select optimal host for a JSON task+candidate_hosts input")
    p_place.add_argument("--model", required=True, help="Path to trained .joblib model")
    p_place.add_argument("--json", required=True, help="JSON string or @filepath with {'task': ..., 'candidate_hosts': [...]}")

    # serve
    p_serve = sub.add_parser("serve", help="Start HTTP REST bridge for Java / CloudSim Plus")
    p_serve.add_argument("--model", required=True, help="Path to trained .joblib model")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind address")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port")
    p_serve.add_argument("--max-cpu", type=float, default=0.90, help="Max host CPU threshold (0..1)")

    args = parser.parse_args()

    if args.command == "train":
        log_parser = GoogleSimLogParser(
            log_path=args.log,
            traces_dir=args.traces_dir,
        )
        analysis = log_parser.parse()
        predictor = TaskEnergyPredictor()
        report = predictor.fit_from_parsed_log(analysis.cloudlets, analysis.power_profile)
        predictor.save(args.out)
        print(json.dumps({"model_saved": args.out, "report": report.__dict__, "pdu_summary": analysis.pdu_summary}, indent=2))

    elif args.command in ("predict", "place"):
        predictor = TaskEnergyPredictor.load(args.model)
        engine = EnergyAwarePlacementEngine(predictor)
        raw_json = Path(args.json[1:]).read_text("utf-8") if args.json.startswith("@") else args.json
        payload = json.loads(raw_json)
        if args.command == "predict":
            task = TaskInput.from_dict(payload["task"])
            host = HostState.from_dict(payload["host"])
            res = predictor.evaluate_task_on_host(task, host)
            print(json.dumps(res.to_dict(), indent=2))
        else:
            task = TaskInput.from_dict(payload["task"])
            hosts = [HostState.from_dict(h) for h in payload["candidate_hosts"]]
            decision = engine.select_host(task, hosts)
            print(json.dumps(decision.to_dict(), indent=2))

    elif args.command == "serve":
        predictor = TaskEnergyPredictor.load(args.model)
        engine = EnergyAwarePlacementEngine(predictor, max_cpu_util_threshold=args.max_cpu)
        PlacementRequestHandler.engine = engine
        server = HTTPServer((args.host, args.port), PlacementRequestHandler)
        print(f"Energy-Aware Placement REST Server listening on http://{args.host}:{args.port}")
        sys.stdout.flush()
        server.serve_forever()


if __name__ == "__main__":
    main()
