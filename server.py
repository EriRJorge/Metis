"""Local HTTP bridge for the browser visualizer and real-digits MNM trainer."""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
from pathlib import Path
from threading import RLock
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent

from experiments.phase4_real_data import DigitContinualTrainer

MAX_BODY_BYTES = 256 * 1024
ALLOWED_TOP_LEVEL = {"visualizer.html", "README.md", "DESIGN.md", "AUDIT_REPORT.md", "docs", "results"}
ALLOWED_EXTENSIONS = {".html", ".md", ".json", ".png"}


class APIError(ValueError):
    """An invalid API request with an HTTP status code."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class LiveSession:
    def __init__(self, *, seed: int = 7, quick: bool = False) -> None:
        self.seed = seed
        self.quick = quick
        self.trainer: DigitContinualTrainer | None = None
        self.lock = RLock()

    def reset(self, payload: dict[str, Any]) -> dict[str, Any]:
        seed = payload.get("seed", self.seed)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise APIError(400, "seed must be an integer")
        with self.lock:
            trainer = DigitContinualTrainer(seed=seed, quick=self.quick)
            self.trainer = trainer
            self.seed = seed
            return trainer.snapshot()

    def current(self) -> DigitContinualTrainer:
        if self.trainer is None:
            raise APIError(409, "Live graph is not initialized; POST /api/reset first")
        return self.trainer

    def step(self) -> dict[str, Any]:
        with self.lock:
            trainer = self.current()
            event = trainer.train_one()
            return {"event": event, "snapshot": trainer.snapshot()}

    def pulse(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            trainer = self.current()
            result = trainer.pulse(payload.get("features"))
            return {**result, "snapshot": trainer.snapshot()}

    def update_params(self, payload: dict[str, Any]) -> dict[str, Any]:
        names = {
            "attraction": "attraction",
            "repulsion": "repulsion",
            "merge_radius": "merge_radius",
            "distance_scale": "distance_scale",
        }
        unknown = set(payload) - set(names)
        if unknown:
            raise APIError(400, f"unknown parameter(s): {', '.join(sorted(unknown))}")
        with self.lock:
            trainer = self.current()
            graph = trainer.graph
            updated: dict[str, float] = {}
            for key, attribute in names.items():
                if key not in payload:
                    continue
                value = payload[key]
                if isinstance(value, bool) or not isinstance(value, (float, int)):
                    raise APIError(400, f"{key} must be numeric")
                number = float(value)
                if not math.isfinite(number) or number < 0:
                    raise APIError(400, f"{key} must be a finite non-negative number")
                if key in ("merge_radius", "distance_scale") and number <= 0:
                    raise APIError(400, f"{key} must be greater than zero")
                if key == "merge_radius" and number >= graph.split_displacement:
                    raise APIError(400, "merge_radius must remain below split_displacement")
                updated[key] = number
            for key, attribute in names.items():
                if key in updated:
                    setattr(graph, attribute, updated[key])
            graph._refresh_archive_ledgers()
            return {"updated": updated, "snapshot": trainer.snapshot()}


class MetisHTTPServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler], session: LiveSession) -> None:
        super().__init__(address, handler)
        self.session = session


class RequestHandler(SimpleHTTPRequestHandler):
    server: MetisHTTPServer

    def _json_response(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _request_json(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError as error:
            raise APIError(400, "invalid Content-Length") from error
        if length < 0 or length > MAX_BODY_BYTES:
            raise APIError(413, "request body is too large")
        if length == 0:
            return {}
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise APIError(400, "request body must be valid JSON") from error
        if not isinstance(payload, dict):
            raise APIError(400, "request body must be a JSON object")
        return payload

    def do_POST(self) -> None:
        path = urlsplit(self.path).path

        def step_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
            if payload:
                raise APIError(400, "/api/step does not accept parameters")
            return self.server.session.step()

        routes = {
            "/api/reset": self.server.session.reset,
            "/api/step": step_endpoint,
            "/api/pulse": self.server.session.pulse,
            "/api/params": self.server.session.update_params,
        }
        handler = routes.get(path)
        if handler is None:
            self._json_response(404, {"error": "unknown API endpoint"})
            return
        try:
            result = handler(self._request_json())
        except APIError as error:
            self._json_response(error.status, {"error": str(error)})
            return
        except ValueError as error:
            self._json_response(400, {"error": str(error)})
            return
        self._json_response(200, result)

    def do_GET(self) -> None:
        if urlsplit(self.path).path == "/":
            self.path = "/visualizer.html"
        decoded_parts = [
            part for part in unquote(urlsplit(self.path).path).split("/")
            if part not in ("", ".", "..")
        ]
        if not decoded_parts or decoded_parts[0] not in ALLOWED_TOP_LEVEL:
            self.send_error(404)
            return
        candidate = (ROOT / Path(*decoded_parts)).resolve()
        try:
            candidate.relative_to(ROOT)
        except ValueError:
            self.send_error(404)
            return
        if not candidate.is_file() or candidate.suffix.lower() not in ALLOWED_EXTENSIONS:
            self.send_error(404)
            return
        super().do_GET()

    def translate_path(self, path: str) -> str:
        parts = [part for part in unquote(urlsplit(path).path).split("/") if part not in ("", ".", "..")]
        return str(ROOT.joinpath(*parts))

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--quick", action="store_true", help="Use a small packaged-digits training subset")
    args = parser.parse_args()
    if ipaddress.ip_address(args.host) != ipaddress.ip_address("127.0.0.1"):
        parser.error("the local bridge binds only to 127.0.0.1")
    session = LiveSession(seed=args.seed, quick=args.quick)
    server = MetisHTTPServer((args.host, args.port), RequestHandler, session)
    print(f"MNM visualizer: http://{args.host}:{args.port}/")
    print("Live Python mode is local-only; press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping MNM server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
