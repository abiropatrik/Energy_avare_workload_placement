"""
CLI and Lightweight REST Server for Runtime Task Placement (`energy_placement`).

Provides:
1. `energy-placement predict`: Predict energy for a single (TaskInput, HostState) JSON payload.
2. `energy-placement place`: Select the best host for a TaskInput across candidate HostStates.
3. `energy-placement serve`: Run a fast HTTP JSON API server on localhost
   so Java (`HttpClient`) or other services can request energy predictions or host placements.
"""

from __future__ import annotations
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
from typing import Any, Dict

from .models import HostState, TaskInput
from .placer import EnergyAwarePlacementEngine, TaskEnergyPredictor


class PlacementRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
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
    parser = argparse.ArgumentParser(description="Energy-Aware Workload Placement Runtime CLI & Server")
    sub = parser.add_subparsers(dest="command", required=True)

    # predict
    p_pred = sub.add_parser("predict", help="Predict marginal energy for a JSON task+host input")
    p_pred.add_argument("--model", default=None, help="Optional path to .joblib model (defaults to bundled model)")
    p_pred.add_argument("--json", required=True, help="JSON string or @filepath with {'task': ..., 'host': ...}")

    # place
    p_place = sub.add_parser("place", help="Select optimal host for a JSON task+candidate_hosts input")
    p_place.add_argument("--model", default=None, help="Optional path to .joblib model (defaults to bundled model)")
    p_place.add_argument("--json", required=True, help="JSON string or @filepath with {'task': ..., 'candidate_hosts': [...]}")

    # serve
    p_serve = sub.add_parser("serve", help="Start HTTP REST bridge for Java / CloudSim Plus")
    p_serve.add_argument("--model", default=None, help="Optional path to .joblib model (defaults to bundled model)")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind address")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port")
    p_serve.add_argument("--max-cpu", type=float, default=0.25, help="Max host CPU threshold (0..1)")
    p_serve.add_argument("--max-ram", type=float, default=0.25, help="Max host RAM threshold (0..1)")

    args = parser.parse_args()

    if args.command in ("predict", "place"):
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
        engine = EnergyAwarePlacementEngine(
            predictor,
            max_cpu_util_threshold=args.max_cpu,
            max_ram_util_threshold=args.max_ram,
        )
        PlacementRequestHandler.engine = engine
        server = HTTPServer((args.host, args.port), PlacementRequestHandler)
        print(f"Energy-Aware Placement REST Server listening on http://{args.host}:{args.port}")
        sys.stdout.flush()
        server.serve_forever()


if __name__ == "__main__":
    main()
