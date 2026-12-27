import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from server import LiveSession, MetisHTTPServer, RequestHandler


def _post(base_url: str, path: str, payload: dict | None = None) -> dict:
    request = Request(
        base_url + path,
        data=json.dumps(payload or {}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=20) as response:
        return json.loads(response.read())


def test_local_server_trains_and_returns_real_data_graph_snapshots() -> None:
    server = MetisHTTPServer(("127.0.0.1", 0), RequestHandler, LiveSession(quick=True))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base_url + "/", timeout=10) as response:
            assert "The Metis Neural Model" in response.read().decode("utf-8")
        with urlopen(base_url + "/AUDIT_REPORT.md", timeout=10) as response:
            assert "Scientific Rigor and Reproducibility Audit" in response.read().decode("utf-8")
        reset = _post(base_url, "/api/reset")
        assert reset["dataset"]["raw_training_replay"] is False
        assert reset["dimension"] == 16

        stepped = _post(base_url, "/api/step")
        assert stepped["event"]["input_class"] in range(6)
        assert stepped["event"]["loss"] > 0
        assert stepped["snapshot"]["training_events"][-1]["predicted_class"] in range(6)

        pulse = _post(base_url, "/api/pulse")
        assert pulse["propagation_trace"]
        updated = _post(base_url, "/api/params", {"distance_scale": 5.5})
        assert updated["updated"]["distance_scale"] == 5.5
        try:
            _post(base_url, "/api/params", {"attraction": 0.05, "merge_radius": 1.0})
        except HTTPError as error:
            assert error.code == 400
        else:
            raise AssertionError("invalid merge radius should be rejected")
        assert server.session.trainer is not None
        assert server.session.trainer.graph.attraction == 0.035
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_step_before_reset_returns_explicit_conflict() -> None:
    server = MetisHTTPServer(("127.0.0.1", 0), RequestHandler, LiveSession(quick=True))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    request = Request(
        f"http://127.0.0.1:{server.server_port}/api/step",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        try:
            urlopen(request, timeout=10)
        except HTTPError as error:
            assert error.code == 409
            assert "POST /api/reset first" in error.read().decode("utf-8")
        else:
            raise AssertionError("step without reset should fail")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
