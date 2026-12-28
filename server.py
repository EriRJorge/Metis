"""HTTP app for the browser visualizer and real-digits MNM trainer."""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import secrets
import time
from http.cookies import SimpleCookie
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


class SessionStore:
    """Bounded in-memory sessions keyed by an unguessable browser cookie."""

    def __init__(self, *, seed: int, quick: bool, initial_session: LiveSession | None = None, max_sessions: int = 32, ttl_seconds: int = 14_400) -> None:
        self.seed = seed
        self.quick = quick
        self.max_sessions = max_sessions
        self.ttl_seconds = ttl_seconds
        self.entries: dict[str, tuple[LiveSession, float]] = {}
        self.legacy_token: str | None = None
        self.lock = RLock()
        if initial_session is not None:
            self.legacy_token = secrets.token_urlsafe(32)
            self.entries[self.legacy_token] = (initial_session, time.monotonic())

    def get(self, token: str | None) -> tuple[str, LiveSession]:
        now = time.monotonic()
        with self.lock:
            expired = [key for key, (_, touched) in self.entries.items() if now - touched > self.ttl_seconds]
            for key in expired:
                del self.entries[key]
            valid = token if token and len(token) == 43 and all(c.isalnum() or c in "_-" for c in token) else None
            if valid is None and self.legacy_token in self.entries:
                valid = self.legacy_token
            if valid in self.entries:
                session, _ = self.entries[valid]
                self.entries[valid] = (session, now)
                return valid, session
            if len(self.entries) >= self.max_sessions:
                oldest = min(self.entries, key=lambda key: self.entries[key][1])
                del self.entries[oldest]
            token = secrets.token_urlsafe(32)
            session = LiveSession(seed=self.seed, quick=self.quick)
            self.entries[token] = (session, now)
            return token, session


class MetisHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        session: LiveSession | None = None,
        *,
        seed: int = 7,
        quick: bool = False,
        secure_cookies: bool = False,
    ) -> None:
        super().__init__(address, handler)
        self.sessions = SessionStore(seed=seed, quick=quick, initial_session=session)
        self.secure_cookies = secure_cookies

    @property
    def session(self) -> LiveSession:
        """Compatibility accessor for legacy local callers and tests."""
        with self.sessions.lock:
            if self.sessions.legacy_token in self.sessions.entries:
                return self.sessions.entries[self.sessions.legacy_token][0]
            if self.sessions.entries:
                return next(iter(self.sessions.entries.values()))[0]
            return LiveSession(seed=7, quick=False)


class RequestHandler(SimpleHTTPRequestHandler):
    server: MetisHTTPServer

    def _json_response(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if hasattr(self, "session_cookie"):
            flags = "; Secure" if self.server.secure_cookies else ""
            self.send_header("Set-Cookie", f"MnmSession={self.session_cookie}; Path=/; HttpOnly; SameSite=Lax; Max-Age=14400{flags}")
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

        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
        except Exception:
            cookie = SimpleCookie()
        supplied = cookie["MnmSession"].value if "MnmSession" in cookie else None
        self.session_cookie, session = self.server.sessions.get(supplied)

        def step_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
            if payload:
                raise APIError(400, "/api/step does not accept parameters")
            return session.step()

        routes = {
            "/api/reset": session.reset,
            "/api/step": step_endpoint,
            "/api/pulse": session.pulse,
            "/api/params": session.update_params,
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
        if urlsplit(self.path).path == "/healthz":
            body = b"ok"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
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
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--quick", action="store_true", help="Use a small packaged-digits training subset")
    parser.add_argument("--secure-cookies", action="store_true", default=os.environ.get("METIS_COOKIE_SECURE", "").lower() in {"1", "true", "yes"})
    args = parser.parse_args()
    try:
        ipaddress.ip_address(args.host)
    except ValueError:
        parser.error("--host must be an IP address")
    server = MetisHTTPServer(
        (args.host, args.port),
        RequestHandler,
        seed=args.seed,
        quick=args.quick,
        secure_cookies=args.secure_cookies,
    )
    print(f"MNM visualizer: http://{args.host}:{args.port}/")
    print("Each browser receives an isolated, temporary live simulation session.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping MNM server.")
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
