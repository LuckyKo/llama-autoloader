"""Regression tests for the "leave no orphans" fix.

Closes three orphan gaps:
  - F-A: /v1/restart must NOT re-exec over an engine whose unload could not be
    verified dead; it re-attempts, force-escalates, then refuses (500) if anything
    is still alive.
  - F-B: a kill-on-close Job Object arms every Windows engine child so an
    ungraceful parent death reaps the whole subtree.
  - list_live_engine_children: the no-orphan invariant (empty after every reap).

These use REAL subprocess children (``sys.executable`` sleeping) so the PID-based
reaper and the Job Object are exercised against actual processes — a patched fake
would only prove the bookkeeping, not the reaping. Each test child is killed in
teardown so the suite itself never leaks an orphan.
"""
from __future__ import annotations

import asyncio
import platform
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import psutil
import pytest

import server
from server import LoadedModel, ModelConfig, list_live_engine_children


def _add_resident_real(mgr, pid: int, model_id: str = "orphan.gguf"):
    """Register a tracked (but un-spawned) model pointing at a real external pid."""
    cfg = ModelConfig.default_for(Path(model_id))
    lm = LoadedModel(
        model_id=model_id,
        gguf_path=Path(model_id),
        config=cfg,
        port=19555,
        process=MagicMock(),  # not a real process; reaping is done via lm.pid below
        pid=pid,
        ready=True,
    )
    mgr.models[model_id] = cfg
    mgr.loaded[model_id] = lm
    return lm


@pytest.fixture
def real_child():
    """A real long-sleeping subprocess, always killed on teardown (no test orphan)."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    yield proc
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=5)


def _pid_live(pid: int) -> bool:
    try:
        p = psutil.Process(pid)
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _wait_pid_gone(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_live(pid):
            return True
        time.sleep(0.1)
    return not _pid_live(pid)


# ---------------------------------------------------------------------------
# F-B + list_live_engine_children: a normal unload reaps the real child.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_unload_all_reaps_real_child(isolated_manager, real_child):
    mgr = isolated_manager
    _add_resident_real(mgr, real_child.pid)
    assert real_child.pid in list_live_engine_children(mgr)

    result = await mgr.unload_all()
    assert result["unloaded_all"] is True
    assert real_child.pid not in list_live_engine_children(mgr)
    assert "orphan.gguf" not in mgr.loaded


@pytest.mark.asyncio
async def test_single_exact_unload_reaps_real_child(isolated_manager, real_child):
    """The exact-single unload primitive that eviction uses also leaves no orphan."""
    mgr = isolated_manager
    _add_resident_real(mgr, real_child.pid, "beta.gguf")
    assert real_child.pid in list_live_engine_children(mgr)

    result = await mgr.unload_model_exact("beta.gguf")
    assert result is not None and result.unloaded is True
    assert real_child.pid not in list_live_engine_children(mgr)


# ---------------------------------------------------------------------------
# F-A escalation primitive: force-terminate the whole tree against a real child.
# ---------------------------------------------------------------------------
def test_force_reap_engine_tree_reaps_real_child(real_child):
    pid = real_child.pid
    assert _pid_live(pid)
    assert server._force_reap_engine_tree(pid, 0) is True
    assert _wait_pid_gone(pid, server.KILL_TREE_DRAIN_TIMEOUT_S)


def test_create_kill_on_close_job_is_best_effort():
    # A pid that does not exist yields no handle (0), never an exception, on any platform.
    assert server._create_kill_on_close_job(2**31 - 1) == 0
    # POSIX never arms a job (covered by start_new_session + killpg in _kill_proc).
    if platform.system() != "Windows":
        assert server._create_kill_on_close_job(1234) == 0
    # A no-op handle release must not raise.
    server._release_engine_job_handle(0)


@pytest.mark.skipif(platform.system() != "Windows", reason="Job Object is Windows-only")
def test_job_object_struct_layout_is_api_correct():
    """Lock the struct F-B actually sends to the Win32 ABI.

    Production arms the job via JobObjectExtendedLimitInformation (class 9), because
    JobObjectBasicLimitInformation (class 2) rejects JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    with ERROR_INVALID_PARAMETER (87). So the struct that matters is
    _JOBOBJECT_EXTENDED_LIMIT_INFORMATION: 64 (nested basic) + 48 (IO_COUNTERS) +
    4*SIZE_T = 144 bytes on x64, with LimitFlags still at byte offset 16 (little-endian)
    inside the nested BasicLimitInformation. Deterministic and API-free; a field
    type/order regression shifts the size or offset and fails here.
    """
    import ctypes
    assert ctypes.sizeof(server._JOBOBJECT_BASIC_LIMIT_INFORMATION) == 64
    ext = server._JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    assert ctypes.sizeof(ext) == 144, f"unexpected extended struct size {ctypes.sizeof(ext)}"
    ext.BasicLimitInformation.LimitFlags = server.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    raw = ctypes.string_at(ctypes.addressof(ext), ctypes.sizeof(ext))
    assert raw[16:20] == bytes.fromhex("00200000"), (
        f"JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE not at offset 16: {raw.hex()}")


@pytest.mark.skipif(platform.system() != "Windows", reason="Job Object is Windows-only")
def test_set_information_job_object_kill_on_close_succeeds():
    """Functional guard: the kernel must ACCEPT the kill-on-close arm.

    The layout test above only pins the buffer bytes; it cannot prove the OS accepts the
    call — the false-positive that let the original bug ship. _create_kill_on_close_job
    sent KILL_ON_JOB_CLOSE on JobObjectBasicLimitInformation (class 2), which the kernel
    rejects with ERROR_INVALID_PARAMETER (87), so the flag was never armed and engine
    children survived an ungraceful parent death. This test calls SetInformationJobObject
    exactly as production does (class 9 + extended struct) and asserts it returns TRUE.
    """
    import ctypes
    hjob = server._kernel32.CreateJobObjectW(None, None)
    assert hjob, f"CreateJobObjectW failed (err {ctypes.get_last_error()})"
    try:
        info = server._JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = server.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = server._kernel32.SetInformationJobObject(
            hjob, server._JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info), ctypes.sizeof(info))
        assert ok, f"SetInformationJobObject rejected (err {ctypes.get_last_error()})"
    finally:
        server._kernel32.CloseHandle(hjob)


@pytest.mark.skipif(platform.system() != "Windows", reason="Job Object is Windows-only")
def test_kill_on_close_job_handle_reaps_child(real_child):
    """Closing the last job-handle must terminate the child (KILL_ON_JOB_CLOSE).

    Skips (rather than fails) when this environment cannot arm/assign a Job Object —
    e.g. the test harness already job-wraps its children, which makes
    AssignProcessToJobObject return ERROR_ACCESS_DENIED. That is an environmental
    precondition, not a production defect: under the autoloader's normal console
    launch the children are free to be assigned (see _create_kill_on_close_job).
    """
    pid = real_child.pid
    handle = server._create_kill_on_close_job(pid)
    if not handle:
        pytest.skip(
            "cannot arm a kill-on-close Job Object here (child likely already in a "
            "job or job ops restricted); F-B is API-correct — the kernel accepts the "
            "class-9 struct+flag (proven by "
            "test_set_information_job_object_kill_on_close_succeeds); layout sanity in "
            "test_job_object_struct_layout_is_api_correct")
    try:
        assert _pid_live(pid)
    finally:
        # Closing our handle is what the OS does automatically when the parent dies.
        server._release_engine_job_handle(handle)
    assert _wait_pid_gone(pid, server.KILL_TREE_DRAIN_TIMEOUT_S), (
        "child survived closing the kill-on-close job handle")


# ---------------------------------------------------------------------------
# F-A: the /v1/restart gate.
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_restart_refuses_reexec_when_engine_unreapable(isolated_manager, monkeypatch):
    """A confirmed-alive engine after re-attempt + forced kill must refuse (500),
    not re-exec — the exact regression F-A fixes (was "re-exec anyway")."""
    mgr = isolated_manager
    _add_resident_real(mgr, 424242424)
    calls: list = []

    async def fake_unload_all():
        return {"unloaded_all": False, "unloaded": [],
                "failed": [{"model": "orphan.gguf", "pid": 424242424,
                            "reason": "tree drain timed out"}]}

    monkeypatch.setattr(mgr, "unload_all", fake_unload_all)
    # The engine survives every escalation.
    monkeypatch.setattr(
        server, "_force_reap_engine_tree",
        lambda pid, job_handle=0: (calls.append(("reap", pid)), False)[1])
    # The gate still sees it alive.
    monkeypatch.setattr(server, "_live_tracked_engine_pids", lambda m: [424242424])

    def spy_restart(reap_all_now=None):  # never actually re-execs in tests
        calls.append(("restart", None))
    import server_restart
    monkeypatch.setattr(server_restart, "restart_server_process", spy_restart)

    resp = await server.restart_server()

    assert getattr(resp, "status_code", None) == 500
    assert any(c[0] == "reap" and c[1] == 424242424 for c in calls), "escalation not attempted"
    assert ("restart", None) not in calls, "must not re-exec over an unreaped engine"


@pytest.mark.asyncio
async def test_restart_reaps_before_reexec_when_engine_reapable(isolated_manager, real_child,
                                                                monkeypatch):
    """When escalation CAN clear the engine, the gate re-execs — and the engine is
    reaped BEFORE restart_server_process is invoked (call order is the guarantee)."""
    mgr = isolated_manager
    pid = real_child.pid
    _add_resident_real(mgr, pid)
    calls: list = []

    async def fake_unload_all():
        # Simulate the in-process unload failing even though the child is killable.
        return {"unloaded_all": False, "unloaded": [],
                "failed": [{"model": "orphan.gguf", "pid": pid,
                            "reason": "tree drain timed out"}]}

    monkeypatch.setattr(mgr, "unload_all", fake_unload_all)
    orig_reap = server._force_reap_engine_tree

    def recorded_reap(p, job_handle=0):
        calls.append(("reap", p))
        return orig_reap(p, job_handle)  # real escalation: kills the real child

    monkeypatch.setattr(server, "_force_reap_engine_tree", recorded_reap)

    def spy_restart(reap_all_now=None):
        calls.append(("restart", None))
    import server_restart
    monkeypatch.setattr(server_restart, "restart_server_process", spy_restart)

    await server.restart_server()

    reap_idx = next(i for i, c in enumerate(calls) if c[0] == "reap" and c[1] == pid)
    assert ("restart", None) in calls, "reaped engine -> should proceed to re-exec"
    assert reap_idx < calls.index(("restart", None)), "engine must be reaped before re-exec"
    assert not _pid_live(pid), "escalation must have terminated the real child"


@pytest.mark.asyncio
async def test_restart_reexecs_on_clean_unload(isolated_manager, monkeypatch):
    """Success path is unchanged: a clean unload_all leaves nothing tracked, the gate
    sees no survivors, and /v1/restart still re-execs. The F-A change must not affect
    the normal restart, and it must still wire the reap callable. (On the old
    're-exec anyway' code the spy would be called WITHOUT reap_all_now -> fails.)
    """
    mgr = isolated_manager
    _add_resident_real(mgr, 424242424)
    calls: list = []

    async def clean_unload_all():
        # Emulate unload_all removing the cleanly unloaded model.
        mgr.loaded.clear()
        return {"unloaded_all": True, "unloaded": ["orphan.gguf"], "failed": []}

    monkeypatch.setattr(mgr, "unload_all", clean_unload_all)

    def spy_restart(reap_all_now=None):
        calls.append(reap_all_now is not None)
    import server_restart
    monkeypatch.setattr(server_restart, "restart_server_process", spy_restart)

    resp = await server.restart_server()

    assert getattr(resp, "status_code", None) != 500, "clean unload must not refuse the restart"
    assert calls == [True], (
        f"expected exactly one re-exec wired with a reap callable, got {calls}")
