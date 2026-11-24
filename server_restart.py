"""Server-restart helper — in-place re-exec on all platforms.

POST /v1/restart calls :func:`restart_server_process`. On POSIX the process
image is replaced (same PID, console, env). On Windows a new process image is
spawned inheriting the current console (no DETACHED_PROCESS / CREATE_NEW_CONSOLE)
with the same interpreter, argv, env and CWD, then the old process exits — the
terminal that started the server stays the running server (nothing is detached,
no hidden child).

The re-exec is deliberately NOT a detached ``subprocess.Popen``: a detached child
would outlive the console and break the "restart in place" contract.
"""

import os
import sys
from typing import Callable, NoReturn, Optional


def restart_server_process(reap_all_now: Optional[Callable[[], None]] = None) -> NoReturn:
    """Re-launch the autoloader server in place via ``os.execl`` (same interpreter + argv + env).

    Does NOT return on success: ``os.execl`` replaces the process image (POSIX) or
    spawns a replacement and exits the old process (Windows). The ``os._exit(1)``
    below is only reached if ``execl`` returns, which happens on failure.

    Windows caveat (os-exit-skips-shutdown-cleanup-orphan): on Windows ``os.execl``
    is implemented as spawn-new-process-then-exit-old, so the OLD process's
    ``atexit`` handlers and Python-level signal handlers are NOT run — the old
    image leaves via a hard transition, not a graceful shutdown. Concretely the
    FastAPI ``_lifespan`` finally block (``_forwarder.stop()`` +
    ``await manager.stop()``) is bypassed entirely. The raw-TCP forwarder is a
    set of daemon threads, so it dies with the old process by construction (no
    orphan). The engine subprocesses (llama-server / bridge launchers, spawned
    via ``subprocess.Popen``) are the real orphan risk: a hard exit leaves them
    running, so the ``/v1/restart`` endpoint explicitly unloads all models
    (``manager.unload_all()``) BEFORE calling this function. The re-exec'd child
    does NOT inherit the old bound sockets (main/internal ports rebind cleanly,
    no EADDRINUSE race). If any other ``atexit``/lifespan cleanup is added later
    that must run on restart, invoke it in the endpoint before the re-exec,
    because the hard exit will skip it.

    ``reap_all_now`` is an optional best-effort callable run ONLY if ``execl``
    returns (its failure path) — it force-releases any still-tracked engine child
    before ``os._exit(1)`` so the failure fallback does not orphan them. Largely
    redundant with the Windows kill-on-close Job Object, which the OS closes at
    process teardown regardless, but kept as belt-and-suspenders.
    """
    os.execl(sys.executable, sys.executable, *sys.argv)
    # execl replacing the image does not return on success. Reaching here means it
    # failed (or returned); reap tracked engine children before the forced exit so the
    # failure path does not orphan them. A reap error must never replace the exit code.
    if reap_all_now is not None:
        try:
            reap_all_now()
        except Exception:  # noqa: BLE001 - best-effort before a forced exit
            pass
    os._exit(1)
