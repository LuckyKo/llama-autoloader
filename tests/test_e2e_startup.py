"""End-to-end startup tests for llama-autoloader.

These drive the REAL ``server.app`` HTTP surface via FastAPI's TestClient, with a
fully isolated ``ModelManager`` (swap-and-restore of ``server.manager``, see
conftest). No real llama.cpp binary or real GGUF model files are required: the
load path is exercised with a mocked readiness boundary (decision 3a) and, as a
best-effort extra, a tiny in-process fake "llama-server" subprocess (decision 3b,
skipped if it can't run on this platform).

Covers (plan §4):
  - Startup happy path over real HTTP (/health, /, /static/*, /v1/models,
    /v1/status, /v1/backends, /v1/settings) with gguf_name + max_ctx_size
    populated from the GGUF bytes we wrote.
  - Startup failure mode (invalid config surfaces an error, not a healthy server).
  - Load/unload lifecycle E2E with mocked readiness.
  - Best-effort real-subprocess fake-backend load E2E (skipif when unavailable).
"""
from __future__ import annotations

import logging
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import yaml

import server
from server import ModelManager, ModelConfig

log = logging.getLogger(__name__)


class _FakeProc:
    """Minimal stand-in for a running llama-server subprocess (mocked readiness)."""
    pid = 987654
    stdout = None
    stderr = None

    def poll(self):
        return None  # still running

    def kill(self):
        pass

    def terminate(self):
        pass

    def wait(self, timeout=None):
        return 0


# ===========================================================================
# Startup happy path (real HTTP via TestClient)
# ===========================================================================

class TestRawPassthrough:
    """``/v1/raw/{model}/{path}`` was documented in both READMEs but never registered,
    so every call 404'd. Drives a REAL loopback HTTP server standing in for the engine."""

    @pytest.fixture()
    def engine(self):
        """A real HTTP server on loopback that echoes method/path/query/body."""
        import json as _json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class Handler(BaseHTTPRequestHandler):
            def _reply(self):
                length = int(self.headers.get("Content-Length") or 0)
                payload = self.rfile.read(length) if length else b""
                body = _json.dumps({
                    "method": self.command,
                    "path": self.path,
                    "x_custom": self.headers.get("X-Custom"),
                    "body": payload.decode("utf-8", "replace"),
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _reply
            do_HEAD = _reply

            def log_message(self, *a):   # silence the default stderr spam
                pass

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            yield srv.server_address[1]
        finally:
            srv.shutdown()
            srv.server_close()

    def _mark_loaded(self, model_id, port):
        """Register a LoadedModel for ``model_id`` without spawning a real process."""
        from pathlib import Path

        from server import LoadedModel, ModelConfig
        lm = LoadedModel(model_id=model_id, gguf_path=Path("x.gguf"),
                         config=ModelConfig(), port=port, process=None)
        lm.ready = True
        lm.pid = 0
        server.manager.loaded[model_id] = lm
        return lm

    def test_forwards_method_path_query_and_body(self, client, engine):
        import json as _json
        data = client.get("/v1/models").json()["data"]
        assert data, "need a model"
        mid = data[0]["id"]
        self._mark_loaded(mid, engine)
        try:
            r = client.post(f"/v1/raw/{mid}/slots/0?action=save&filename=state.bin",
                            json={"hello": "world"})
            assert r.status_code == 200, r.text
            got = _json.loads(r.text)
            assert got["method"] == "POST"
            assert got["path"] == "/slots/0?action=save&filename=state.bin"
            assert "world" in got["body"]
        finally:
            server.manager.loaded.pop(mid, None)

    def test_unknown_model_404(self, client, engine):
        assert client.get("/v1/raw/definitely-not-a-model/props").status_code == 404

    def test_known_but_unloaded_model_503(self, client):
        data = client.get("/v1/models").json()["data"]
        mid = data[0]["id"]
        server.manager.loaded.pop(mid, None)
        r = client.get(f"/v1/raw/{mid}/slots")
        assert r.status_code == 503
        assert "not loaded" in r.text

    def test_does_not_jit_load(self, client, engine):
        """/v1/raw must NOT spawn a model on a typo'd path - a 503 is the better answer."""
        data = client.get("/v1/models").json()["data"]
        mid = data[0]["id"]
        server.manager.loaded.pop(mid, None)
        before = set(server.manager.loaded)
        client.get(f"/v1/raw/{mid}/slots")
        assert set(server.manager.loaded) == before, "must not have loaded anything"


class TestStartupHappyPath:
    def test_health_root(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["models_loaded"] == 0

    def test_health_v1_alias(self, client):
        r = client.get("/v1/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_index_html(self, client):
        r = client.get("/")
        assert r.status_code == 200
        # index.html is served as HTMLResponse; it contains the app title.
        assert "<html" in r.text.lower()
        # The static dir ships an index.html with a recognizable marker.
        assert "llama" in r.text.lower() or "autoloader" in r.text.lower()

    def test_static_app_js(self, client):
        r = client.get("/static/app.js")
        assert r.status_code == 200
        assert len(r.content) > 0

    def test_static_styles_css(self, client):
        r = client.get("/static/styles.css")
        assert r.status_code == 200
        assert len(r.content) > 0
        css = r.text
        # Regression guard: the WebUI must not animate forever or blur the sticky
        # header. Either one keeps the browser producing composited frames while the
        # tab is focused, and that GPU work steals time from llama-server on the same
        # card (observed as a ~10-20% generation slowdown). The modal overlay may
        # still use backdrop-filter: it is transient and only visible when opened.
        # Strip comments first so the prose explaining the rule cannot trip it.
        decls = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
        assert re.search(r"animation\s*:[^;]*\binfinite\b", decls) is None
        header_block = decls.split("header {", 1)[1].split("}", 1)[0]
        assert "backdrop-filter" not in header_block

    def test_status_and_backend_select_per_engine(self, client, seeded_manager):
        """BUG_0026: status publishes the engine list + per-engine defaults, and
        POST /v1/backend/select {engine, backend} stores/persists a bridge engine's
        global default. llama.cpp keeps its own selected_backend path."""
        mgr = seeded_manager
        d = mgr.backends_dir / "ninfer-A"
        d.mkdir(parents=True, exist_ok=True)
        (d / "ninfer-serve.exe").write_bytes(b"")
        mgr.engines["ninfer"] = {
            "enabled": True,
            "label": "NInfer",
            "argv": ["ninfer-serve.exe", "{artifact}"],
        }

        def launcher_with_ninfer_backend(expected):
            """Read status until the cached snapshot reflects `expected`.

            The manager's background status updater shares the TestClient loop; a build
            that started before the mutation can otherwise land in the cache after we
            clear it. Retrying is deterministic and keeps the test off private timing.
            """
            body = {}
            for _ in range(40):
                mgr._status_cache = None
                body = client.get("/v1/status").json().get("launcher", {})
                if body.get("engine_selected_backends", {}).get("ninfer") == expected:
                    return body
                time.sleep(0.05)
            return body

        launcher = launcher_with_ninfer_backend("")
        assert [e["name"] for e in launcher["engines"]] == ["llama", "ninfer"]
        assert launcher["engines"][1]["label"] == "NInfer"
        assert launcher["engine_selected_backends"] == {"llama": mgr.selected_backend,
                                                        "ninfer": ""}

        r = client.post("/v1/backend/select",
                        json={"engine": "ninfer", "backend": "ninfer-A"})
        assert r.status_code == 200
        assert r.json()["selected_backend"] == "ninfer-A"
        assert mgr.engine_selected_backend("ninfer") == "ninfer-A"

        launcher = launcher_with_ninfer_backend("ninfer-A")
        assert launcher["engine_selected_backends"]["ninfer"] == "ninfer-A"
        persisted = yaml.safe_load(Path(server.CONFIG_PATH).read_text(encoding="utf-8"))
        assert persisted["launcher"]["engine_selected_backends"]["ninfer"] == "ninfer-A"

        # Clean 400s for a typo'd engine or a backend dir that engine cannot run.
        assert client.post("/v1/backend/select", json={"engine": "nope"}).status_code == 400
        assert client.post("/v1/backend/select",
                           json={"engine": "ninfer", "backend": "llama-only"}).status_code == 400

    def test_models_populated_from_gguf_bytes(self, client):
        """Proves scan + GGUF metadata read end-to-end: gguf_name and max_ctx_size
        come from the exact bytes written in conftest's seeded_manager."""
        r = client.get("/v1/models")
        assert r.status_code == 200
        data = {m["id"]: m for m in r.json()["data"]}

        assert set(data) == {"model-a.gguf", "model-b.gguf", "model-c.gguf"}

        a = data["model-a.gguf"]
        assert a["gguf_name"] == "Alpha Model"
        assert a["max_ctx_size"] == 4096
        # Display name was promoted from metadata (was unedited stem at scan time).
        assert a["name"] == "Alpha Model"

        b = data["model-b.gguf"]
        assert b["gguf_name"] == "Beta Model"
        assert b["max_ctx_size"] == 8192

        c = data["model-c.gguf"]
        assert c["gguf_name"] == "Gamma Model"
        assert c["max_ctx_size"] is None  # no context_length in its GGUF bytes

    def test_status_coherent(self, client):
        r = client.get("/v1/status")
        assert r.status_code == 200
        s = r.json()
        assert s["models_total"] == 3
        assert s["models_loaded"] == 0
        launcher = s["launcher"]
        # Launcher host/port match the isolated config.
        assert launcher["host"] == "127.0.0.1"
        assert launcher["port"] == 19123
        # Backends list present (empty here, no backend dirs seeded).
        assert isinstance(launcher["backends"], list)

    def test_backends_endpoint(self, client):
        r = client.get("/v1/backends")
        assert r.status_code == 200
        body = r.json()
        # No backends dir contents -> empty list; resolved binary is the fallback.
        assert body["backends"] == []
        assert body["selected_backend"] == ""
        assert body["default_binary"] == "llama-server"
        assert body["resolved_global_binary"] == "llama-server"

    def test_model_type_override_roundtrip(self, client):
        """PUT model_type pins the group; "" resets to auto-detection; junk is a 400."""
        data = client.get("/v1/models").json()["data"]
        assert data, "expected at least one discovered model"
        mid = data[0]["id"]

        # /v1/models carries the resolved projection the WebUI renders from; the
        # single-model endpoint nests the raw config one level down under "config".
        listed = {m["id"]: m for m in data}[mid]
        auto_type = listed["model_type"]
        assert listed["model_type_override"] == ""
        assert listed["auxiliary"] is False

        # 1. Pin to a different type.
        target = "audio" if auto_type != "audio" else "text"
        r = client.put(f"/v1/models/{mid}/config", json={"model_type": target})
        assert r.status_code == 200, r.text
        after = {m["id"]: m for m in client.get("/v1/models").json()["data"]}[mid]
        assert after["model_type"] == target
        assert after["model_type_override"] == target, "a pinned type must persist"

        # 2. Reset to auto-detection -> effective type reverts, override clears.
        r = client.put(f"/v1/models/{mid}/config", json={"model_type": ""})
        assert r.status_code == 200, r.text
        after = {m["id"]: m for m in client.get("/v1/models").json()["data"]}[mid]
        assert after["model_type_override"] == ""
        assert after["model_type"] == auto_type

        # 3. An unknown type is rejected rather than silently stored.
        r = client.put(f"/v1/models/{mid}/config", json={"model_type": "not-a-type"})
        assert r.status_code == 400, r.text
        after = {m["id"]: m for m in client.get("/v1/models").json()["data"]}[mid]
        assert after["model_type_override"] == ""

    def test_settings_defaults(self, client):
        r = client.get("/v1/settings")
        assert r.status_code == 200
        s = r.json()
        assert s["idle_timeout_seconds"] == 3600
        assert s["max_loaded_models"] == 4
        assert s["base_port"] == 19001
        assert s["host"] == "127.0.0.1"
        assert s["port"] == 19123

    def test_settings_update_roundtrip(self, client):
        # PATCH a couple of settings; the endpoint persists to manager.cfg (the
        # isolated tmp config) and returns the updated view.
        r = client.put("/v1/settings", json={"idle_timeout_seconds": 120, "max_loaded_models": 2})
        assert r.status_code == 200
        s = r.json()
        assert s["idle_timeout_seconds"] == 120
        assert s["max_loaded_models"] == 2

    def test_settings_validation_rejects_bad(self, client):
        r = client.put("/v1/settings", json={"idle_timeout_seconds": -5})
        assert r.status_code == 400


# ===========================================================================
# Startup failure mode
# ===========================================================================

class TestStartupFailure:
    def test_invalid_config_raises_not_healthy(self, tmp_path):
        """A config that fails validate_config must surface an error at construction,
        not silently produce a healthy server."""
        from tests.conftest import build_cfg
        cfg = build_cfg(tmp_path)
        cfg["launcher"]["port"] = 99999  # out of range -> ValueError
        with pytest.raises(ValueError, match="port"):
            ModelManager.validate_config(cfg)

    def test_module_import_fails_on_bad_config(self, tmp_path):
        """import server with an invalid AUTOLOADER_CONFIG raises RuntimeError."""
        import os
        # Build a genuinely invalid yaml config (port out of range).
        cfg_file = tmp_path / "_test_bad_config.yaml"
        try:
            cfg_file.write_text(
                "launcher:\n  host: 127.0.0.1\n  port: 99999\n"
                "models:\n  root_dir: ./x\nllama_server:\n  binary: b\n"
            )
            env = {**os.environ, "AUTOLOADER_CONFIG": str(cfg_file)}
            # Fresh import in a subprocess so the module-level guard runs.
            code = (
                "import os; os.environ['AUTOLOADER_CONFIG']=r'%s';\n"
                "try:\n    import server\n    print('NO_ERROR')\n"
                "except RuntimeError as e:\n    print('RAISED', str(e)[:40])\n"
            ) % cfg_file.as_posix()
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
            assert "NO_ERROR" not in out.stdout
            assert "RAISED" in out.stdout
        finally:
            if cfg_file.exists():
                cfg_file.unlink()


# ===========================================================================
# Load/unload lifecycle E2E (deterministic, mocked readiness — decision 3a)
# ===========================================================================

class TestLoadUnloadLifecycle:
    def test_load_ready_then_unload(self, client):
        """POST load -> model ready:true with a port; status reflects it; unload removes it."""
        # Mock the subprocess spawn + readiness boundary so no real binary is needed.
        fake_proc = _FakeProc()

        def fake_popen(argv, *a, **k):
            return fake_proc

        with patch("server.subprocess.Popen", side_effect=fake_popen), \
             patch.object(server.ModelManager, "_wait_until_ready", new=AsyncMock(return_value=True)):
            r = client.post("/v1/models/model-a.gguf/load")
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["ready"] is True
            port = body["port"]
            assert isinstance(port, int) and port > 0

        # /v1/status now shows the model loaded & ready.
        s = client.get("/v1/status").json()
        assert s["models_loaded"] == 1
        up = {u["id"]: u for u in s["uptime_models"]}
        assert "model-a.gguf" in up
        assert up["model-a.gguf"]["ready"] is True
        assert up["model-a.gguf"]["port"] == port

        # /v1/models reflects loaded + ready + port.
        m = {x["id"]: x for x in client.get("/v1/models").json()["data"]}
        assert m["model-a.gguf"]["loaded"] is True
        assert m["model-a.gguf"]["ready"] is True
        assert m["model-a.gguf"]["port"] == port

        # Unload -> removed from status.
        r = client.post("/v1/models/model-a.gguf/unload")
        assert r.status_code == 200
        s2 = client.get("/v1/status").json()
        assert s2["models_loaded"] == 0
        m2 = {x["id"]: x for x in client.get("/v1/models").json()["data"]}
        assert m2["model-a.gguf"]["loaded"] is False
        assert m2["model-a.gguf"]["port"] is None

    def test_load_failure_unloads_and_503(self, client):
        """If readiness never comes, the load unloads and the endpoint returns 503."""
        fake_proc = _FakeProc()
        with patch("server.subprocess.Popen", side_effect=lambda *a, **k: fake_proc), \
             patch.object(server.ModelManager, "_wait_until_ready", new=AsyncMock(return_value=False)):
            r = client.post("/v1/models/model-a.gguf/load")
            assert r.status_code == 503
        # Model must not remain loaded after a failed load.
        s = client.get("/v1/status").json()
        assert s["models_loaded"] == 0

    def test_load_unknown_model_404(self, client):
        r = client.post("/v1/models/does-not-exist.gguf/load")
        assert r.status_code == 404


# ===========================================================================
# Best-effort REAL subprocess fake-backend load E2E (decision 3b)
# ===========================================================================

_FAKE_SERVER_SCRIPT = r"""
import sys, socket, threading, http.server

def _port(argv):
    if "--port" in argv:
        return int(argv[argv.index("--port") + 1])
    raise SystemExit("no --port in argv")

class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")
    def log_message(self, *a):
        pass

def main():
    port = _port(sys.argv[1:])
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    # Keep the process alive until terminated; block on a socket accept loop.
    import time
    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
"""


def _can_run_fake_backend() -> bool:
    """Return True if we can spawn a Python subprocess that binds a port here.

    Retries the probe up to 3 times: under full-suite load (many subprocesses
    spawned in quick succession) the first attempt's one-shot 5s deadline can be
    exceeded by slow Python startup / port bind, producing a false-negative skip.
    """
    import time
    import urllib.request

    for _attempt in range(3):
        try:
            # Quick capability probe: spawn the fake on an ephemeral port, hit /health.
            port = _free_port()
            proc = subprocess.Popen(
                [sys.executable, "-c", _FAKE_SERVER_SCRIPT, "--port", str(port)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            try:
                deadline = 5.0
                start = time.time()
                while time.time() - start < deadline:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as resp:
                            if resp.status == 200:
                                return True
                    except Exception:
                        pass
                    time.sleep(0.1)
            finally:
                _kill_proc(proc)
                # Let the OS release the bound port (Windows TIME_WAIT) before retrying.
                time.sleep(0.2)
        except Exception:
            pass
    return False


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _kill_proc(proc):
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except Exception as e:
        log.warning(f"Error terminating fake backend proc {getattr(proc, 'pid', '?')}: {e}")
    try:
        proc.kill()
    except Exception as e:
        log.warning(f"Error killing fake backend proc {getattr(proc, 'pid', '?')}: {e}")


@pytest.mark.skipif(not _can_run_fake_backend(), reason="fake backend subprocess can't run on this platform")
class TestRealSubprocessLoad:
    def test_real_spawn_wait_ready_unload(self, client):
        """Drive the TRUE spawn -> _wait_until_ready (real HTTP /health) -> ready
        pipeline using a genuine Python child process as the fake llama-server.

        We patch subprocess.Popen to launch our fake (which parses --port and binds
        it), but we do NOT patch _wait_until_ready — the real readiness poll runs
        against the child's live /health endpoint. This is best-effort and skipped
        if a Python subprocess can't bind/serve on this platform.
        """
        mgr = server.manager  # the isolated manager swapped in by conftest

        # Capture the REAL Popen before patching (server.subprocess IS the global
        # subprocess module, so patching it would otherwise recurse into itself).
        real_popen = subprocess.Popen

        def fake_popen(argv, *a, **k):
            # argv[0] is the "binary"; replace it with our real python child that
            # serves /health on the --port passed by to_launch_args.
            return real_popen([sys.executable, "-c", _FAKE_SERVER_SCRIPT] + list(argv[1:]),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

        try:
            with patch("server.subprocess.Popen", side_effect=fake_popen):
                r = client.post("/v1/models/model-a.gguf/load")
                assert r.status_code == 200, r.text
                body = r.json()
                assert body["ready"] is True
                port = body["port"]

                # The child must actually be serving /health on that port.
                import urllib.request
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                    assert resp.status == 200

                # Unload -> process killed, port freed.
                r = client.post("/v1/models/model-a.gguf/unload")
                assert r.status_code == 200
                s = client.get("/v1/status").json()
                assert s["models_loaded"] == 0
        finally:
            # Belt-and-suspenders cleanup: kill any lingering child and free the port.
            for lm in list(mgr.loaded.values()):
                _kill_proc(lm.process)
            # Let the OS release the bound port (Windows TIME_WAIT) before the next test.
            time.sleep(0.2)


# ===========================================================================
# DELETE /v1/models/{model_id} — engine bridge card deletion
# ===========================================================================

class TestDeleteModelEndpoint:
    """Regression tests for delete_model_ep (atomic check-and-claim under manager._lock).

    Uses the shared ``client`` / ``seeded_manager`` fixtures (an isolated ModelManager
    swapped into server.manager). Bridge cards are seeded directly into manager.models
    with a non-llama ``engine`` (``is_bridge`` is a property on that field); no real
    engine config, subprocess, or GPU is involved.
    """

    def test_delete_bridge_card_happy_path(self, client, seeded_manager, tmp_path):
        """Deleting an engine BRIDGE card: 200 + {id, deleted:True}, removed from
        manager.models, and the card file is unlinked."""
        mgr = seeded_manager
        cards = tmp_path / "cards"
        cards.mkdir()
        mgr.cards_dir = cards
        mid = "my-bridge-card"
        mgr.models[mid] = ModelConfig(engine="strata")
        card_file = cards / f"{mid}.json"
        card_file.write_text('{"exe": "engine.exe"}', encoding="utf-8")

        r = client.delete(f"/v1/models/{mid}")
        assert r.status_code == 200, r.text
        assert r.json() == {"id": mid, "deleted": True}
        assert mid not in mgr.models
        assert not card_file.exists()

    def test_delete_non_bridge_rejected(self, client, seeded_manager):
        """Deleting a llama/GGUF (non-bridge) model: 400 with the bridge-only message,
        and the model is NOT removed from manager.models."""
        mgr = seeded_manager
        mid = "model-a.gguf"  # a seeded llama GGUF (is_bridge is False)
        assert mid in mgr.models
        assert not mgr.models[mid].is_bridge

        r = client.delete(f"/v1/models/{mid}")
        assert r.status_code == 400, r.text
        assert "Only engine bridge cards can be deleted" in r.json()["detail"]
        assert mid in mgr.models  # NOT removed

    def test_delete_unknown_id_404(self, client, seeded_manager):
        """Deleting an id that does not resolve: 404."""
        r = client.delete("/v1/models/does-not-exist.gguf")
        assert r.status_code == 404
        assert "Model not found" in r.json()["detail"]

    def test_delete_idempotent_when_already_claimed(self, client, seeded_manager, monkeypatch):
        """Guard the atomic-claim branch: if the card resolved but was already claimed
        (popped) by a concurrent delete, the endpoint is an idempotent no-op (200), not
        404/500, and state stays clean.

        The branch is only reachable under concurrency (both callers resolve while the
        card is still present, then one claims it). We simulate that post-race state
        deterministically: resolve_model_id returns the id, but the card is already gone
        from manager.models.
        """
        mgr = seeded_manager
        mid = "race-card"
        monkeypatch.setattr(mgr, "resolve_model_id_strict", AsyncMock(return_value=mid))
        assert mid not in mgr.models  # already claimed by the "other" delete

        r = client.delete(f"/v1/models/{mid}")
        assert r.status_code == 200, r.text
        assert r.json() == {"id": mid, "deleted": True}
        assert mid not in mgr.models  # stays clean — no re-add

    def test_delete_sequential_double_returns_404(self, client, seeded_manager, tmp_path):
        """A purely SEQUENTIAL second delete of the same id returns 404 (resolve_model_id
        returns None once the card is popped), NOT 500, without corrupting state. Pins the
        real sequential behavior; the idempotent 200 path is concurrency-only (see the
        test above).
        """
        mgr = seeded_manager
        cards = tmp_path / "cards"
        cards.mkdir()
        mgr.cards_dir = cards
        mid = "seq-card"
        mgr.models[mid] = ModelConfig(engine="strata")
        (cards / f"{mid}.json").write_text('{"exe": "engine.exe"}', encoding="utf-8")

        r1 = client.delete(f"/v1/models/{mid}")
        assert r1.status_code == 200, r1.text
        assert r1.json() == {"id": mid, "deleted": True}

        r2 = client.delete(f"/v1/models/{mid}")
        assert r2.status_code == 404, r2.text
        assert mid not in mgr.models
