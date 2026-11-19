"""Regression tests locking in current behavior of server.py core logic.

These are unit/integration-level tests that do NOT drive the HTTP surface (that's
test_e2e_startup.py). They build their own isolated ModelManager via the shared
``isolated_manager`` fixture and assert on behavior directly.

Covers (plan §3):
  - GGUF binary parser matrix (_read_gguf_metadata / _read_gguf_name)
  - _ensure_gguf_name: caching, idempotency, concurrency
  - validate_config
  - resolve_binary priority
  - _allocate_port / _is_port_available + port exhaustion
  - ModelConfig.to_launch_args
  - state save/list/load/delete (path logic; network parts mocked)
"""
from __future__ import annotations

import asyncio
import json
import socket
import struct
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import server
from server import (
    ModelConfig,
    ModelManager,
    _read_gguf_metadata,
    _read_gguf_name,
    _classify_model_type,
    _port_in_use,
    _resolve_internal_port,
)
from tests import gguf_bytes as gb


# NOTE: Tests that drive coroutines are written as ``async def`` (pytest-asyncio
# auto mode, see pytest.ini). Each such test gets its own event loop with correct
# creation/cleanup lifecycle — this avoids the Windows ProactorEventLoop
# socketpair buffer exhaustion (OSError 10055) that a module-scope shared loop
# would cause at collection time. Synchronous tests stay plain ``def``.

# ===========================================================================
# GGUF binary parser matrix
# ===========================================================================

class TestGGUFParser:
    def test_missing_file(self):
        assert _read_gguf_metadata(Path("/nonexistent/x.gguf")) == (None, None)

    def test_invalid_magic(self, tmp_path):
        p = tmp_path / "bad.gguf"
        p.write_bytes(b"NOT_GGUF_DATA" * 50)
        assert _read_gguf_metadata(p) == (None, None)

    def test_corrupt_header_counts(self, tmp_path):
        # Magic OK but kvs is absurd -> early return (None, None)
        p = tmp_path / "corrupt.gguf"
        p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1_000_001))
        assert _read_gguf_metadata(p) == (None, None)

    def test_name_and_ctx_uint32(self, tmp_path):
        p = tmp_path / "m.gguf"
        gb.write_gguf(p, name="N", max_ctx=4096, ctx_vtype=gb.UINT32)
        assert _read_gguf_metadata(p) == ("N", 4096)

    def test_name_and_ctx_uint64(self, tmp_path):
        p = tmp_path / "m.gguf"
        gb.write_gguf(p, name="U64", max_ctx=32768, ctx_vtype=gb.UINT64)
        assert _read_gguf_metadata(p) == ("U64", 32768)

    def test_name_and_ctx_int64(self, tmp_path):
        p = tmp_path / "m.gguf"
        gb.write_gguf(p, name="I64", max_ctx=65536, ctx_vtype=gb.INT64)
        assert _read_gguf_metadata(p) == ("I64", 65536)

    def test_name_and_ctx_int32(self, tmp_path):
        p = tmp_path / "m.gguf"
        gb.write_gguf(p, name="I32", max_ctx=2048, ctx_vtype=gb.INT32)
        assert _read_gguf_metadata(p) == ("I32", 2048)

    def test_missing_name(self, tmp_path):
        p = tmp_path / "m.gguf"
        gb.write_gguf(p, name=None, max_ctx=4096)
        assert _read_gguf_metadata(p) == (None, 4096)

    def test_missing_ctx(self, tmp_path):
        p = tmp_path / "m.gguf"
        gb.write_gguf(p, name="OnlyName", max_ctx=None)
        assert _read_gguf_metadata(p) == ("OnlyName", None)

    def test_skips_float32_bool_array(self, tmp_path):
        skip_fields = [
            ("some.float", gb.FLOAT32, struct.pack("<f", 1.5)),
            ("some.bool", gb.BOOL, b"\x01"),
            ("some.arr", gb.ARRAY, struct.pack("<IQ", 4, 3) + struct.pack("<III", 1, 2, 3)),
        ]
        p = tmp_path / "m.gguf"
        gb.write_gguf(p, name="SkipModel", max_ctx=4096, skip_fields=skip_fields)
        assert _read_gguf_metadata(p) == ("SkipModel", 4096)

    def test_unknown_vtype_returns_none(self, tmp_path):
        p = tmp_path / "m.gguf"
        p.write_bytes(gb.make_gguf_unknown_vtype(unknown_vtype=13))
        assert _read_gguf_metadata(p) == (None, None)

    def test_read_gguf_name_delegates(self, tmp_path):
        p = tmp_path / "m.gguf"
        gb.write_gguf(p, name="DelegateName", max_ctx=1024)
        assert _read_gguf_name(p) == "DelegateName"

    def test_read_gguf_name_failure_returns_none(self):
        assert _read_gguf_name(Path("/nonexistent/x.gguf")) is None


# ===========================================================================
# _ensure_gguf_name
# ===========================================================================

def _make_ensure_manager(tmp_path, name="Ensure Name", max_ctx=4096):
    """Build a manager with one model whose GGUF has known metadata."""
    cfg = build_cfg_local(tmp_path)
    mgr = ModelManager(cfg)
    p = mgr.root_dir / "m.gguf"
    gb.write_gguf(p, name=name, max_ctx=max_ctx)
    mgr.scan()
    return mgr


def build_cfg_local(tmp_path):
    from tests.conftest import build_cfg
    return build_cfg(tmp_path)


class TestEnsureGGUFName:
    async def test_sets_gguf_name_and_max_ctx(self, tmp_path):
        mgr = _make_ensure_manager(tmp_path, name="Alpha", max_ctx=4096)
        # scan() already populated these; reset to prove lazy fill works.
        cfg = mgr.models["m.gguf"]
        cfg.gguf_name = ""
        cfg.max_ctx_size = None
        assert cfg.name == "Alpha"  # scan set display name from metadata

        with patch.object(server, "_read_gguf_info", wraps=server._read_gguf_info) as spy:
            await mgr._ensure_gguf_name("m.gguf")

        assert cfg.gguf_name == "Alpha"
        assert cfg.max_ctx_size == 4096
        # The lazy path must also fill the classification fields (arch + model_type),
        # which is why it now reads the full header rather than just name/context.
        assert cfg.model_type == "text"
        assert spy.call_count >= 1

    async def test_defaults_display_name_to_stem_when_unedited(self, tmp_path):
        mgr = _make_ensure_manager(tmp_path, name="FreshName", max_ctx=2048)
        cfg = mgr.models["m.gguf"]
        # Simulate a config where display name is still the stem (unedited).
        cfg.name = "m"  # stem of m.gguf
        cfg.gguf_name = ""
        cfg.max_ctx_size = None
        await mgr._ensure_gguf_name("m.gguf")
        assert cfg.gguf_name == "FreshName"
        assert cfg.name == "FreshName"  # unedited -> promoted to metadata name

    async def test_does_not_overwrite_explicit_user_name(self, tmp_path):
        mgr = _make_ensure_manager(tmp_path, name="MetadataName", max_ctx=2048)
        cfg = mgr.models["m.gguf"]
        cfg.name = "My Custom Display Name"  # user-edited
        cfg.gguf_name = ""
        cfg.max_ctx_size = None
        await mgr._ensure_gguf_name("m.gguf")
        assert cfg.gguf_name == "MetadataName"
        assert cfg.name == "My Custom Display Name"  # preserved

    async def test_sets_max_ctx_only_when_none(self, tmp_path):
        mgr = _make_ensure_manager(tmp_path, name="X", max_ctx=4096)
        cfg = mgr.models["m.gguf"]
        cfg.max_ctx_size = 7777  # pre-existing value
        cfg.gguf_name = ""
        await mgr._ensure_gguf_name("m.gguf")
        assert cfg.max_ctx_size == 7777  # not overwritten

    async def test_idempotent_no_reread(self, tmp_path):
        mgr = _make_ensure_manager(tmp_path, name="CacheMe", max_ctx=4096)
        cfg = mgr.models["m.gguf"]
        assert cfg.gguf_name == "CacheMe" and cfg.max_ctx_size == 4096

        with patch.object(server, "_read_gguf_info", wraps=server._read_gguf_info) as spy:
            await mgr._ensure_gguf_name("m.gguf")
        assert spy.call_count == 0, "cached config must not trigger a re-read"

    async def test_concurrent_ensure_consistent(self, tmp_path):
        mgr = _make_ensure_manager(tmp_path, name="Conc", max_ctx=4096)
        cfg = mgr.models["m.gguf"]
        # Force a cold cache so the concurrent calls all race to read.
        cfg.gguf_name = ""
        cfg.max_ctx_size = None

        with patch.object(server, "_read_gguf_info", wraps=server._read_gguf_info) as spy:
            await asyncio.gather(*[mgr._ensure_gguf_name("m.gguf") for _ in range(20)])

        assert cfg.gguf_name == "Conc"
        assert cfg.max_ctx_size == 4096
        # The design permits benign duplicate reads: the read happens OUTSIDE the lock
        # (asyncio.to_thread), so concurrent cold-cache callers can all race to read.
        # The count is bounded by N (one read per task, no unbounded re-reads) — we fire
        # 20 tasks, so the reliable ceiling is exactly N=20. (Tighter values like 10 are
        # flaky: with a cold cache all 20 observe it before any result is written back.)
        assert 1 <= spy.call_count <= 20


# ===========================================================================
# Model type classification
# ===========================================================================

class TestModelTypeClassification:
    """_classify_model_type decides which WebUI group a card lands in.

    The cases below are lifted from the real library on this box, so a regression here
    means a real card visibly moves groups.
    """

    @staticmethod
    def _cls(filename, arch=None, gguf_type=None, override=""):
        info = {"arch": arch, "gguf_type": gguf_type}
        return _classify_model_type(Path(filename), info, override)

    # --- 2. vision projector: metadata first, filename as fallback ---
    def test_mmproj_from_gguf_type_metadata(self):
        # A projector whose filename carries no "mmproj" marker at all.
        assert self._cls("proj-F16.gguf", arch="clip", gguf_type="mmproj") == "mmproj"

    def test_mmproj_from_filename_when_metadata_absent(self):
        assert self._cls("mmproj-F16.gguf") == "mmproj"
        assert self._cls("Qwen3.6-35B-A3B-mmproj-BF16.gguf") == "mmproj"

    # --- 3. auxiliary components beat the architecture table ---
    def test_codec_filename_beats_shared_arch(self):
        # yue2-vae and yue2-3b both report arch "audiocpp"; only the name separates them.
        assert self._cls("yue2-vae-f32.gguf", arch="audiocpp") == "codec"
        assert self._cls("yue2-3b-q8_0.gguf", arch="audiocpp") == "audio"

    def test_codec_arch_when_name_is_generic(self):
        assert self._cls("WavTokenizer-Large-75-Q4_0.gguf", arch="wavtokenizer-dec") == "codec"

    def test_draft_from_filename_and_assistant_arch(self):
        assert self._cls("mtp-gemma-4-31B-it.gguf", arch="gemma4-assistant") == "draft"
        # An engine naming the draft head "<arch>-assistant" needs no filename marker.
        assert self._cls("spec.gguf", arch="llama-assistant") == "draft"

    # --- 4/5. architecture table, then filename families ---
    def test_native_vlm_arch_is_vision(self):
        assert self._cls("Qwen3-VL-4B-Instruct-Q8_0.gguf", arch="qwen3vl") == "vision"

    def test_tts_arch(self):
        assert self._cls("Kokoro_no_espeak_Q4.gguf", arch="kokoro") == "audio"

    def test_generic_arch_rescued_by_filename(self):
        # OuteTTS is built on OLMo: arch says "olmo", carries no audio tensors, and the
        # filename is the only remaining signal.
        assert self._cls("OuteTTS-0.3-1B-Q4_0.gguf", arch="olmo") == "audio"

    def test_encoder_only_arch_is_embedding(self):
        assert self._cls("Laya-BF16.gguf", arch="modern-bert") == "embedding"

    def test_asr_arch(self):
        assert self._cls("whisper-large-v3-turbo-Q5.gguf", arch="whisper") == "asr"

    # --- 6. default ---
    @pytest.mark.parametrize("name,arch", [
        ("llama-3.2-1b-instruct-q8_0.gguf", "llama"),
        ("Qwen3.8-27B-UD-Q4_K_XL.gguf", "qwen35"),
        ("gemma-4-31B-scotoma-2-Q4_K_S.gguf", "gemma4"),
        ("Agents-A1-APEX-I-Quality.gguf", "qwen35moe"),
    ])
    def test_plain_decoders_are_text(self, name, arch):
        assert self._cls(name, arch) == "text"

    def test_no_metadata_at_all_is_text(self):
        assert self._cls("mystery.gguf") == "text"

    def test_none_path_is_safe(self):
        assert _classify_model_type(None, {}) == "text"

    # --- 1. the sidecar override wins over everything ---
    def test_override_beats_detection(self):
        assert self._cls("OuteTTS-0.3-1B-Q4_0.gguf", arch="olmo", override="text") == "text"
        # Even an mmproj file can be pinned to another type.
        assert self._cls("mmproj-F16.gguf", gguf_type="mmproj", override="vision") == "vision"

    def test_invalid_override_falls_back_to_detection(self):
        # A hand-edited sidecar must not be able to produce a type the UI can't render.
        assert self._cls("m.gguf", arch="qwen3vl", override="bogus") == "vision"

    # --- wiring: the whole pipeline, not just the classifier ---
    def test_scan_assigns_types_and_arch(self, tmp_path):
        from tests.conftest import build_cfg
        mgr = ModelManager(build_cfg(tmp_path))
        p = mgr.root_dir / "text-model.gguf"
        gb.write_gguf(p, name="TextModel", max_ctx=8192)
        q = mgr.root_dir / "mmproj-text-model-f16.gguf"
        gb.write_gguf(q, name="Proj", max_ctx=None)
        mgr.scan()
        cfg = mgr.models["text-model.gguf"]
        assert cfg.model_type == "text"     # filename, not a projector
        assert cfg.arch == ""               # dummy GGUF carries no general.architecture
        # The projector is still filtered out of the registry and paired, as before.
        assert "mmproj-text-model-f16.gguf" not in mgr.models
        assert mgr.mmproj_paths.get("text-model.gguf") == q

    def test_sidecar_override_survives_rescan(self, tmp_path):
        from tests.conftest import build_cfg
        mgr = ModelManager(build_cfg(tmp_path))
        p = mgr.root_dir / "m.gguf"
        gb.write_gguf(p, name="M", max_ctx=1024)
        mgr.scan()
        # Simulate a WebUI type pin, which persists the override to the sidecar.
        mgr.models["m.gguf"].type_override = "audio"
        mgr.models["m.gguf"].save(p)
        mgr.scan()                                     # rescan must not clobber it
        cfg = mgr.models["m.gguf"]
        assert cfg.type_override == "audio"
        assert cfg.model_type == "audio"

    def test_auto_detected_type_is_not_persisted_as_an_override(self, tmp_path):
        """A merely auto-detected type must never masquerade as a user's pinned choice.

        Regression: save() used to persist the effective type, so the first unrelated
        sidecar edit froze the classification and the UI showed a "pinned" badge forever.
        """
        from tests.conftest import build_cfg
        mgr = ModelManager(build_cfg(tmp_path))
        p = mgr.root_dir / "m.gguf"
        gb.write_gguf(p, name="M", max_ctx=1024)
        mgr.scan()
        cfg = mgr.models["m.gguf"]
        assert cfg.model_type == "text" and cfg.type_override == ""
        cfg.save(p)                                    # e.g. user edited the tags
        import json as _json
        sidecar = _json.loads(p.with_suffix(p.suffix + ".json").read_text())
        assert "model_type" not in sidecar, "derived type must not be written to the sidecar"
        assert "arch" not in sidecar, "derived arch must not be written to the sidecar"
        assert sidecar.get("type_override", "") == ""

    async def test_list_models_exposes_classification(self, tmp_path):
        from tests.conftest import build_cfg
        mgr = ModelManager(build_cfg(tmp_path))
        gb.write_gguf(mgr.root_dir / "m.gguf", name="M", max_ctx=1024)
        mgr.scan()
        payload = (await mgr.list_models())[0]
        assert payload["model_type"] == "text"
        assert payload["model_type_override"] == ""
        assert payload["model_type_label"] == "Text Generation"
        assert payload["auxiliary"] is False


# ===========================================================================
# Multi-instance port resolution
# ===========================================================================

class TestMultiInstancePorts:
    """Contract for running several autoloaders side by side.

    The app binds three things: the main port (forwarder), an internal FastAPI port, and
    a base port for spawned engines. ``--port`` used to move only the first, so running a
    second instance died with a bare ``WinError 10048`` after the forwarder had already
    bound. These lock the resolution rules that replaced that.
    """

    @staticmethod
    def _listener():
        """A genuinely bound + LISTENING loopback socket.

        Real loopback pair, never ``socket.socketpair()`` - on Windows socketpair ignores
        settimeout and blocks forever.
        """
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        return s

    def test_port_in_use_false_when_free(self):
        s = self._listener()
        port = s.getsockname()[1]
        s.close()
        assert _port_in_use(port) is False

    def test_port_in_use_true_when_listening(self):
        s = self._listener()
        try:
            assert _port_in_use(s.getsockname()[1]) is True
        finally:
            s.close()

    def test_free_port_is_returned_unchanged(self):
        s = self._listener()
        port = s.getsockname()[1]
        s.close()
        assert _resolve_internal_port(port, explicit=False) == (port, None)

    def test_implicit_busy_port_auto_advances(self):
        """The default internal port being taken must not stop a second instance."""
        s = self._listener()
        busy = s.getsockname()[1]
        try:
            port, advanced_from = _resolve_internal_port(busy, explicit=False)
            assert advanced_from == busy, "must report what it moved away from (for logging)"
            assert port > busy
            assert _port_in_use(port) is False, "must land on a genuinely free port"
        finally:
            s.close()

    def test_explicit_busy_port_fails_fast(self):
        """A port the user NAMED must not be silently moved."""
        s = self._listener()
        busy = s.getsockname()[1]
        try:
            with pytest.raises(SystemExit) as excinfo:
                _resolve_internal_port(busy, explicit=True)
            assert "already in use" in str(excinfo.value)
        finally:
            s.close()

    def test_exhausted_range_fails_fast(self):
        s = self._listener()
        busy = s.getsockname()[1]
        try:
            with pytest.raises(SystemExit) as excinfo:
                _resolve_internal_port(busy, explicit=False, max_tries=0)
            assert "No free internal port" in str(excinfo.value)
        finally:
            s.close()

    def test_base_port_flag_moves_the_engine_range(self, tmp_path):
        """--base-port must actually relocate engine ports, not just parse."""
        from tests.conftest import build_cfg
        mgr = ModelManager(build_cfg(tmp_path, base_port=19001))
        mgr.base_port = 21500                       # what --base-port does at startup
        gb.write_gguf(mgr.root_dir / "m.gguf", name="M", max_ctx=1024)
        mgr.scan()
        assert mgr._allocate_port("m.gguf") >= 21500

    def test_two_instances_do_not_collide_on_engine_ports(self, tmp_path):
        """A second instance must not hand out a port the first is really listening on.

        ``_allocate_port`` only knows about ITS OWN manager's loaded set, so cross-instance
        safety comes from ``_is_port_available`` probing the real socket. Simulate instance A
        by actually listening on the port it would have picked.
        """
        from tests.conftest import build_cfg
        b = ModelManager(build_cfg(tmp_path, base_port=22000))
        gb.write_gguf(b.root_dir / "m.gguf", name="M", max_ctx=1024)
        b.scan()
        chosen = b._allocate_port("m.gguf")           # first pick, nothing bound yet

        occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        occupied.bind(("127.0.0.1", chosen))
        occupied.listen(1)                            # instance A now owns it
        try:
            assert _port_in_use(chosen) is True, "sanity: the fake owner is reachable"
            assert b._allocate_port("m.gguf") != chosen, (
                "must skip a port another instance is actually listening on")
        finally:
            occupied.close()


class TestMmprojPairingRules:
    """Auto-pairing must not hand a projector to a model that cannot use one.

    Regression (found 2026-10-18): a directory holding ONE projector and SEVERAL models
    gave the projector to all of them, because the rule was "exactly one sibling mmproj ->
    pair it" with no notion of which models were actually eligible.
    """

    def _mgr(self, tmp_path):
        from tests.conftest import build_cfg
        mgr = ModelManager(build_cfg(tmp_path))
        return mgr

    def test_single_model_single_projector_still_pairs(self, tmp_path):
        """The common case must not regress: one model + one projector in a directory."""
        mgr = self._mgr(tmp_path)
        root = mgr.root_dir
        gb.write_gguf(root / "model-a.gguf", name="A", max_ctx=1024)
        proj = root / "mmproj-a.gguf"
        gb.write_gguf(proj, name="Proj", max_ctx=None)
        mgr.scan()
        assert mgr.mmproj_paths.get("model-a.gguf") == proj

    def test_auxiliary_type_is_never_auto_paired(self, tmp_path):
        """A draft/MTP model has no vision tower; it must not inherit its sibling's projector."""
        mgr = self._mgr(tmp_path)
        root = mgr.root_dir
        # 'mtp-' in the name classifies as MODEL_TYPE_DRAFT via the filename rule.
        draft = root / "mtp-gemma-31B-it.gguf"
        gb.write_gguf(draft, name="Draft", max_ctx=None)
        mgr.scan()
        assert mgr.models["mtp-gemma-31B-it.gguf"].model_type == "draft"
        proj = root / "mmproj-a.gguf"
        gb.write_gguf(proj, name="Proj", max_ctx=None)
        mgr.scan()
        assert "mtp-gemma-31B-it.gguf" not in mgr.mmproj_paths, \
            "a draft model must never be auto-paired a vision projector"
        argv = mgr.models["mtp-gemma-31B-it.gguf"].to_launch_args(
            draft, 9001, "", mmproj_full_path=mgr.mmproj_paths.get("mtp-gemma-31B-it.gguf"))
        assert "--mmproj" not in argv

    def test_explicit_mmproj_file_is_still_honoured_for_auxiliary(self, tmp_path):
        """An explicit sidecar value is the user's decision - never override it."""
        mgr = self._mgr(tmp_path)
        root = mgr.root_dir
        draft = root / "mtp-gemma-31B-it.gguf"
        gb.write_gguf(draft, name="Draft", max_ctx=None)
        proj = root / "mmproj-a.gguf"
        gb.write_gguf(proj, name="Proj", max_ctx=None)
        cfg = mgr.scan() and mgr.models["mtp-gemma-31B-it.gguf"]
        cfg.mmproj_file = "mmproj-a.gguf"       # user set it deliberately
        paired = mgr._pair_mmproj(draft, cfg, [proj])
        assert paired == proj

    def test_lone_projector_not_handed_to_several_models(self, tmp_path):
        """Two eligible models + one projector: pair on a name match, else leave unpaired."""
        mgr = self._mgr(tmp_path)
        root = mgr.root_dir
        gb.write_gguf(root / "alpha-model.gguf", name="Alpha", max_ctx=1024)
        gb.write_gguf(root / "beta-model.gguf", name="Beta", max_ctx=1024)
        proj = root / "mmproj-unrelated.gguf"    # name matches neither model
        gb.write_gguf(proj, name="Proj", max_ctx=None)
        mgr.scan()
        # No defensible name match -> neither model is silently given the projector.
        assert mgr.mmproj_paths == {}, \
            "an unrelated projector must not be attached to every sibling model"

    def test_lone_projector_goes_to_the_named_match(self, tmp_path):
        """Two eligible models + one projector: a clear name match still wins."""
        mgr = self._mgr(tmp_path)
        root = mgr.root_dir
        gb.write_gguf(root / "alpha-model.gguf", name="Alpha", max_ctx=1024)
        gb.write_gguf(root / "beta-model.gguf", name="Beta", max_ctx=1024)
        proj = root / "mmproj-alpha.gguf"         # clearly belongs to alpha-model
        gb.write_gguf(proj, name="Proj", max_ctx=None)
        mgr.scan()
        assert mgr.mmproj_paths.get("alpha-model.gguf") == proj
        assert "beta-model.gguf" not in mgr.mmproj_paths

    def test_list_mmproj_files_uses_the_same_rule_as_scan(self, tmp_path):
        """#3: update_config must not apply a different (filename-only) detection rule.

        A projector whose filename says nothing about mmproj but whose header says
        general.type == "mmproj" must still be found by _list_mmproj_files().
        """
        mgr = self._mgr(tmp_path)
        proj = mgr.root_dir / "proj-F16.gguf"
        proj.write_bytes(_gguf_with_general_type("mmproj", "clip"))
        mgr.scan()
        assert "proj-F16.gguf" not in mgr.models, "must be filtered out of the registry"
        assert mgr._list_mmproj_files() == [proj], \
            "update_config must see the same projector set scan() does"

    def test_list_mmproj_files_notices_a_newly_added_projector(self, tmp_path):
        """The fingerprint cache must not mask a projector dropped in after the scan."""
        mgr = self._mgr(tmp_path)
        gb.write_gguf(mgr.root_dir / "model-a.gguf", name="A", max_ctx=1024)
        mgr.scan()
        assert mgr._list_mmproj_files() == []
        late = mgr.root_dir / "mmproj-late.gguf"
        gb.write_gguf(late, name="Proj", max_ctx=None)
        assert mgr._list_mmproj_files() == [late], \
            "a projector added after scan() must be discovered without a rescan"


class TestMmprojProvenance:
    """Vision provenance: which projector gives a model vision, and how we decided.

    A bare "vision" tag made the pairing a one-way invisible fact, and projectors get no
    card of their own, so a projector attached to nothing was undetectable from the UI.
    """

    def _mgr(self, tmp_path):
        from tests.conftest import build_cfg
        return ModelManager(build_cfg(tmp_path))

    def test_sidecar_projector_reports_explicit(self, tmp_path):
        mgr = self._mgr(tmp_path)
        model = mgr.root_dir / "alpha.gguf"
        proj = mgr.root_dir / "mmproj-alpha.gguf"
        gb.write_gguf(model, name="Alpha", max_ctx=1024)
        gb.write_gguf(proj, name="Proj", max_ctx=None)
        cfg = server.ModelConfig.load(model)
        cfg.mmproj_file = proj.name
        cfg.save(model)
        mgr.scan()
        assert mgr.mmproj_source.get("alpha.gguf") == "explicit"

    def test_inferred_projector_reports_auto(self, tmp_path):
        mgr = self._mgr(tmp_path)
        gb.write_gguf(mgr.root_dir / "alpha.gguf", name="Alpha", max_ctx=1024)
        proj = mgr.root_dir / "mmproj-alpha.gguf"
        gb.write_gguf(proj, name="Proj", max_ctx=None)
        mgr.scan()
        assert mgr.mmproj_paths.get("alpha.gguf") == proj
        assert mgr.mmproj_source.get("alpha.gguf") == "auto"

    def test_provenance_is_read_before_the_inferred_name_is_written_back(self, tmp_path):
        """scan() writes an inferred name back into cfg.mmproj_file.

        If provenance were read afterwards, "auto" would be reported as "explicit" and
        the distinction this whole feature exists for would be permanently lost.
        """
        mgr = self._mgr(tmp_path)
        gb.write_gguf(mgr.root_dir / "alpha.gguf", name="Alpha", max_ctx=1024)
        gb.write_gguf(mgr.root_dir / "mmproj-alpha.gguf", name="Proj", max_ctx=None)
        mgr.scan()
        # The sidecar-config value is now populated by the scan...
        assert mgr.models["alpha.gguf"].mmproj_file == "mmproj-alpha.gguf"
        # ...yet provenance still knows the difference.
        assert mgr.mmproj_source.get("alpha.gguf") == "auto"

    def test_unpaired_model_has_no_source(self, tmp_path):
        mgr = self._mgr(tmp_path)
        gb.write_gguf(mgr.root_dir / "alpha.gguf", name="Alpha", max_ctx=1024)
        mgr.scan()
        assert "alpha.gguf" not in mgr.mmproj_paths
        assert "alpha.gguf" not in mgr.mmproj_source

    def test_trailing_space_in_sidecar_resolves_to_canonical_path(self, tmp_path):
        """A hand-edited sidecar carrying "mmproj-F16.gguf " must not poison the Path.

        pathlib preserves the trailing space, so the resolved Path would not equal the
        canonical one from rglob - breaking every path comparison AND emitting a --mmproj
        launch arg with a stray space inside the quotes. It only appeared to work because
        Windows file APIs tolerate trailing spaces.
        """
        mgr = self._mgr(tmp_path)
        model = mgr.root_dir / "alpha.gguf"
        proj = mgr.root_dir / "mmproj-alpha.gguf"
        gb.write_gguf(model, name="Alpha", max_ctx=1024)
        gb.write_gguf(proj, name="Proj", max_ctx=None)
        cfg = server.ModelConfig.load(model)
        cfg.mmproj_file = "mmproj-alpha.gguf "     # trailing space, as seen in the wild
        cfg.save(model)
        mgr.scan()
        resolved = mgr.mmproj_paths.get("alpha.gguf")
        assert resolved is not None, "a trailing space must not break resolution"
        assert str(resolved) == str(proj), "resolved path must be canonical"
        assert resolved == proj, "must equal the rglob path, not a look-alike"
        argv = mgr.models["alpha.gguf"].to_launch_args(
            model, 9001, "", mmproj_full_path=resolved)
        mmproj_arg = argv[argv.index("--mmproj") + 1]
        assert mmproj_arg == str(proj), "launch arg must not carry a trailing space"

    def test_inventory_reports_owner_and_flags_orphans(self, tmp_path):
        """GET /v1/mmproj must name the owner, and count an orphan as unpaired.

        The orphan is the bug class this feature was added to expose, so it has to be
        visible rather than merely absent.
        """
        from fastapi.testclient import TestClient
        import server as srv_mod

        mgr = self._mgr(tmp_path)
        gb.write_gguf(mgr.root_dir / "alpha.gguf", name="Alpha", max_ctx=1024)
        gb.write_gguf(mgr.root_dir / "mmproj-alpha.gguf", name="Proj", max_ctx=None)
        gb.write_gguf(mgr.root_dir / "orphan-mmproj.gguf", name="Proj2", max_ctx=None)
        mgr.scan()

        old = srv_mod.manager
        srv_mod.manager = mgr
        try:
            client = TestClient(srv_mod.app)
            r = client.get("/v1/mmproj")
            assert r.status_code == 200
            body = r.json()
            assert body["count"] == 2
            assert body["unpaired"] == 1
            by_name = {p["name"]: p for p in body["projectors"]}
            assert by_name["mmproj-alpha.gguf"]["owner"] == "alpha.gguf"
            assert by_name["mmproj-alpha.gguf"]["source"] == "auto"
            assert by_name["orphan-mmproj.gguf"]["owner"] == ""
        finally:
            srv_mod.manager = old


def _gguf_with_general_type(gguf_type: str, arch: str) -> bytes:
    """A minimal GGUF header carrying general.type / general.architecture as strings."""
    kvs = [("general.architecture", arch), ("general.type", gguf_type)]
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)))
    for key, val in kvs:
        kb = key.encode("utf-8")
        vb = val.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        buf += struct.pack("<I", 8)                       # value type 8 = STRING
        buf += struct.pack("<Q", len(vb)) + vb
    return bytes(buf)


# ===========================================================================
# validate_config
# ===========================================================================

class TestValidateConfig:
    def test_valid(self):
        from tests.conftest import build_cfg
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            cfg = build_cfg(Path(d))
            ModelManager.validate_config(cfg)  # should not raise

    def _cfg(self, tmp_path):
        from tests.conftest import build_cfg
        return build_cfg(tmp_path)

    def test_missing_launcher(self, tmp_path):
        cfg = self._cfg(tmp_path)
        cfg.pop("launcher")
        with pytest.raises(ValueError, match="launcher"):
            ModelManager.validate_config(cfg)

    def test_bad_port_range(self, tmp_path):
        cfg = self._cfg(tmp_path)
        cfg["launcher"]["port"] = 70000
        with pytest.raises(ValueError, match="port"):
            ModelManager.validate_config(cfg)

    def test_missing_models_section(self, tmp_path):
        cfg = self._cfg(tmp_path)
        cfg.pop("models")
        with pytest.raises(ValueError, match="models"):
            ModelManager.validate_config(cfg)

    def test_missing_root_dir(self, tmp_path):
        cfg = self._cfg(tmp_path)
        cfg["models"]["root_dir"] = None
        with pytest.raises(ValueError, match="root_dir"):
            ModelManager.validate_config(cfg)

    def test_bad_idle_timeout(self, tmp_path):
        cfg = self._cfg(tmp_path)
        cfg["models"]["idle_timeout_seconds"] = 0
        with pytest.raises(ValueError, match="idle_timeout_seconds"):
            ModelManager.validate_config(cfg)

    def test_bad_max_loaded(self, tmp_path):
        cfg = self._cfg(tmp_path)
        cfg["models"]["max_loaded_models"] = 0
        with pytest.raises(ValueError, match="max_loaded_models"):
            ModelManager.validate_config(cfg)

    def test_missing_llama_server(self, tmp_path):
        cfg = self._cfg(tmp_path)
        cfg.pop("llama_server")
        with pytest.raises(ValueError, match="llama_server"):
            ModelManager.validate_config(cfg)

    def test_missing_binary(self, tmp_path):
        cfg = self._cfg(tmp_path)
        cfg["llama_server"]["binary"] = ""
        with pytest.raises(ValueError, match="binary"):
            ModelManager.validate_config(cfg)


# ===========================================================================
# resolve_binary priority
# ===========================================================================

class TestResolveBinary:
    def _mk_backend(self, mgr, name, exe_name="llama-server.exe"):
        bdir = mgr.backends_dir / name
        bdir.mkdir(parents=True, exist_ok=True)
        exe = bdir / exe_name
        exe.write_text("fake")
        return str(exe)

    def test_priority_1_per_model(self, tmp_path):
        from tests.conftest import build_cfg
        mgr = ModelManager(build_cfg(tmp_path))
        per_model_exe = self._mk_backend(mgr, "permodel")
        global_exe = self._mk_backend(mgr, "global")
        mgr.selected_backend = "global"
        cfg = ModelConfig.default_for(Path("m.gguf"))
        cfg.backend = "permodel"
        assert mgr.resolve_binary(cfg) == per_model_exe

    def test_priority_2_global_selected(self, tmp_path):
        from tests.conftest import build_cfg
        mgr = ModelManager(build_cfg(tmp_path))
        global_exe = self._mk_backend(mgr, "global")
        mgr.selected_backend = "global"
        cfg = ModelConfig.default_for(Path("m.gguf"))
        assert mgr.resolve_binary(cfg) == global_exe

    def test_priority_3_first_scanned(self, tmp_path):
        from tests.conftest import build_cfg
        mgr = ModelManager(build_cfg(tmp_path))
        # No selected backend; create a scanned backend.
        exe = self._mk_backend(mgr, "scanned")
        cfg = ModelConfig.default_for(Path("m.gguf"))
        assert mgr.resolve_binary(cfg) == exe

    def test_priority_4_fallback(self, tmp_path):
        from tests.conftest import build_cfg
        mgr = ModelManager(build_cfg(tmp_path))
        # No backends present -> fall back to self.binary
        cfg = ModelConfig.default_for(Path("m.gguf"))
        assert mgr.resolve_binary(cfg) == mgr.binary

    def test_none_model_uses_global_or_scanned(self, tmp_path):
        from tests.conftest import build_cfg
        mgr = ModelManager(build_cfg(tmp_path))
        global_exe = self._mk_backend(mgr, "global")
        mgr.selected_backend = "global"
        assert mgr.resolve_binary(None) == global_exe


# ===========================================================================
# Port allocation
# ===========================================================================

class TestPortAllocation:
    def test_allocate_returns_available(self, isolated_manager):
        port = isolated_manager._allocate_port()
        assert isinstance(port, int)
        assert port >= isolated_manager.base_port
        assert isolated_manager._is_port_available(port) is True

    def test_allocate_increments_next(self, isolated_manager):
        before = isolated_manager.next_port
        p1 = isolated_manager._allocate_port()
        assert isolated_manager.next_port > before
        assert p1 >= before

    def test_is_port_available_false_when_bound(self, isolated_manager):
        # Bind a LISTENING socket (no SO_REUSEADDR) so a second bind genuinely
        # fails on both Windows and POSIX. (SO_REUSEADDR alone does not prevent
        # double-bind on Windows.)
        import socket
        port = isolated_manager._allocate_port()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", port))
        s.listen(1)
        try:
            assert isolated_manager._is_port_available(port) is False
        finally:
            s.close()

    def test_exhaustion_raises(self, isolated_manager):
        # Force every candidate in the 500-window to be "used" so allocation fails.
        with patch.object(isolated_manager, "_is_port_available", return_value=False):
            with pytest.raises(RuntimeError, match="No available ports"):
                isolated_manager._allocate_port()

    def test_skips_used_ports(self, isolated_manager):
        from server import LoadedModel
        # Occupy base_port via a fake loaded model.
        cfg = ModelConfig.default_for(Path("x.gguf"))
        lm = LoadedModel("x.gguf", Path("x.gguf"), cfg, isolated_manager.base_port,
                         MagicMock(), ready=True, pid=1)
        isolated_manager.loaded["x.gguf"] = lm
        port = isolated_manager._allocate_port()
        assert port != isolated_manager.base_port


# ===========================================================================
# to_launch_args
# ===========================================================================

class TestToLaunchArgs:
    def test_basic(self):
        # Use a Windows-safe path (str(Path("/m")) -> "\\m" on Windows).
        cfg = ModelConfig(ctx_size=4096, n_gpu_layers=50)
        model_path = Path("C:/models/m.gguf")
        args = cfg.to_launch_args(model_path, 8080, "")
        assert args[0:2] == ["--model", str(model_path)]
        assert "--host" in args and "127.0.0.1" in args
        assert args[args.index("--port") + 1] == "8080"
        assert args[args.index("--ctx-size") + 1] == "4096"
        assert args[args.index("--n-gpu-layers") + 1] == "50"

    def test_alias_when_model_id(self):
        cfg = ModelConfig()
        args = cfg.to_launch_args(Path("/m"), 8080, "", model_id="my-model.gguf")
        assert args[args.index("--alias") + 1] == "my-model.gguf"

    def test_no_alias_without_model_id(self):
        cfg = ModelConfig()
        args = cfg.to_launch_args(Path("/m"), 8080, "")
        assert "--alias" not in args

    def test_extra_default_args_split(self):
        cfg = ModelConfig()
        args = cfg.to_launch_args(Path("/m"), 8080, "--no-webui --parallel 1")
        assert "--no-webui" in args
        assert "1" in args

    def test_model_args_appended_last(self):
        cfg = ModelConfig(args="--temp 0.7")
        args = cfg.to_launch_args(Path("/m"), 8080, "")
        assert args[-2:] == ["--temp", "0.7"]

    def test_mmproj_included_when_exists(self, tmp_path):
        mmproj = tmp_path / "clip.gguf"
        mmproj.write_bytes(b"x")
        cfg = ModelConfig(use_mmproj=True)
        args = cfg.to_launch_args(Path("/m"), 8080, "", mmproj_full_path=mmproj)
        assert "--mmproj" in args
        assert str(mmproj) in args

    def test_mmproj_excluded_when_missing(self, tmp_path):
        missing = tmp_path / "nope.gguf"
        cfg = ModelConfig(use_mmproj=True)
        args = cfg.to_launch_args(Path("/m"), 8080, "", mmproj_full_path=missing)
        assert "--mmproj" not in args

    def test_slot_save_dir(self, tmp_path):
        cfg = ModelConfig()
        args = cfg.to_launch_args(Path("/m"), 8080, "", slot_save_dir=tmp_path)
        assert "--slot-save-path" in args
        assert str(tmp_path) in args


# ===========================================================================
# State save / list / load / delete (path logic; network mocked)
# ===========================================================================

class _FakeSlotResponse:
    """Minimal stand-in for an httpx.Response (only the attrs the probe loop
    reads: .status_code and .text)."""

    def __init__(self, status_code: int, text: str):
        self.status_code = status_code
        self.text = text


class _FakeSlotClient:
    """Stand-in for the httpx.AsyncClient set at server.py:1096.

    Parity with the real interface used by _perform_slot_action and teardown:
    .post(url, json=, timeout=) -> response, and .aclose() (called by mgr.stop()).
    Records each .post URL so tests can assert the exact probe sequence.
    """

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    async def post(self, url, json=None, timeout=None):
        self.calls.append(url)
        return self._responses.pop(0)

    async def aclose(self):
        pass


class TestState:
    @pytest.fixture()
    def mgr(self, isolated_manager):
        # One loaded model so save_state/load_state have a target.
        cfg = ModelConfig.default_for(Path("m.gguf"))
        lm = MagicMock()
        lm.port = 19500
        lm.ready = True
        lm.config = cfg
        lm.state_path = None
        isolated_manager.models["m.gguf"] = cfg
        isolated_manager.loaded["m.gguf"] = lm
        return isolated_manager

    async def test_save_state_writes_file(self, mgr):
        # The real _perform_slot_save writes the state file over HTTP; emulate
        # that side effect so save_state's post-conditions hold.
        async def fake_save(port, path, timeout=None, model_id=None):
            Path(path).write_bytes(b"state-data")

        with patch.object(mgr, "_perform_slot_save", new=AsyncMock(side_effect=fake_save)) as mock_save:
            path = await mgr.save_state("m.gguf", "default")
        assert path.exists()
        assert path.name == "m.gguf.default.bin"
        # _perform_slot_save called with the model's port and the state path.
        args, _ = mock_save.call_args
        assert args[0] == 19500
        assert Path(args[1]) == path

    async def test_list_states(self, mgr):
        (mgr.save_state_dir / "m.gguf.default.bin").write_bytes(b"1")
        (mgr.save_state_dir / "m.gguf.convo1.bin").write_bytes(b"2")
        labels = await mgr.list_states("m.gguf")
        # list_states strips the "<model_id>." prefix, so labels are the bare slot
        # names (server.list_states; commit 68e79bc "fix(state): list_states label mangled").
        assert set(labels) == {"default", "convo1"}

    async def test_list_states_empty(self, mgr):
        assert await mgr.list_states("m.gguf") == []

    async def test_save_state_unloaded_model_names_the_unsaved_label(self, mgr):
        """A park-time save for an evicted model says what was not saved (BUG_0024)."""
        from fastapi import HTTPException

        mgr.loaded.pop("m.gguf")
        with pytest.raises(HTTPException) as exc:
            await mgr.save_state("m.gguf", "Compressor_warm")

        assert exc.value.status_code == 400
        assert "not resident" in exc.value.detail
        assert "Compressor_warm" in exc.value.detail
        assert "not saved" in exc.value.detail

    async def test_save_state_unknown_model_names_the_unsaved_label(self, mgr):
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc:
            await mgr.save_state("no-such-model", "Parked")

        assert exc.value.status_code == 400
        assert "does not resolve" in exc.value.detail
        assert "Parked" in exc.value.detail

    async def test_load_state_restores_when_loaded(self, mgr):
        (mgr.save_state_dir / "m.gguf.default.bin").write_bytes(b"state")
        with patch.object(mgr, "_perform_slot_restore", new=AsyncMock()) as mock_restore:
            path = await mgr.load_state("m.gguf", "default")
        assert path.exists()
        args, _ = mock_restore.call_args
        assert args[0] == 19500

    async def test_delete_state(self, mgr):
        p = mgr.save_state_dir / "m.gguf.default.bin"
        p.write_bytes(b"x")
        await mgr.delete_state("m.gguf", "default")
        assert not p.exists()

    async def test_delete_state_missing_raises(self, mgr):
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc:
            await mgr.delete_state("m.gguf", "missing")
        assert exc.value.status_code == 404

    # --- slot-action probe loop: engine-error classification (regression) ---
    # Reproduces: a genuine structured 400 from the engine was probed 3x and
    # surfaced as a misleading 500 that discarded the engine's real reason.

    async def test_slot_action_structured_engine_error_is_terminal(self, mgr):
        # Engine understood the request and refused it (structured 400). The
        # other endpoint shapes perform the SAME operation, so they must NOT
        # be probed; the engine's own code/message must surface.
        fake = _FakeSlotClient([
            _FakeSlotResponse(400, '{"error":{"code":"slot_save_failed",'
                                   '"message":"slot holds no retained session",'
                                   '"type":"invalid_request_error"}}'),
        ])
        mgr.client = fake
        state_path = mgr.save_state_dir / "m.gguf.default.bin"
        with pytest.raises(server.EngineSlotError) as exc:
            await mgr._perform_slot_action("save", 19500, state_path)
        assert len(fake.calls) == 1  # other shapes NOT probed
        assert exc.value.code == "slot_save_failed"
        assert exc.value.message == "slot holds no retained session"
        assert exc.value.status_code == 400

    async def test_slot_action_bare_404_then_200_still_probes_and_succeeds(self, mgr):
        # A bare 404 (no structured body) legitimately means "this endpoint
        # shape is unsupported" — the loop must continue to the next shape.
        fake = _FakeSlotClient([
            _FakeSlotResponse(404, ""),
            _FakeSlotResponse(200, ""),
        ])
        mgr.client = fake
        state_path = mgr.save_state_dir / "m.gguf.default.bin"
        assert await mgr._perform_slot_action("save", 19500, state_path) is True
        assert len(fake.calls) == 2  # first rejected, second accepted

    async def test_slot_action_all_404_raises_generic_runtime_error(self, mgr):
        # Unsupported on every shape → unchanged generic RuntimeError (→ 500),
        # NOT an EngineSlotError. Probes all three shapes, and the final error
        # carries the FIRST probe's body, never a later probe's.
        fake = _FakeSlotClient([
            _FakeSlotResponse(404, "FIRST-MARKER-aaa"),
            _FakeSlotResponse(404, "SECOND-MARKER-bbb"),
            _FakeSlotResponse(404, "THIRD-MARKER-ccc"),
        ])
        mgr.client = fake
        state_path = mgr.save_state_dir / "m.gguf.default.bin"
        with pytest.raises(RuntimeError) as exc:
            await mgr._perform_slot_action("save", 19500, state_path)
        assert not isinstance(exc.value, server.EngineSlotError)
        assert len(fake.calls) == 3
        msg = str(exc.value)
        assert "failed across all slot endpoints" in msg
        assert "FIRST-MARKER-aaa" in msg
        assert "SECOND-MARKER-bbb" not in msg
        assert "THIRD-MARKER-ccc" not in msg

    async def test_slot_action_5xx_with_structured_body_stays_generic_500(self, mgr):
        # A 5xx that DOES carry a structured error body must NOT become an
        # EngineSlotError: the status_code < 500 gate wins, the >=500 break fires,
        # and the result is the generic RuntimeError (→ caller 500). Locks the
        # load-bearing interaction between the structured check and the 5xx break.
        fake = _FakeSlotClient([
            _FakeSlotResponse(500, '{"error":{"code":"oom","message":"upstream OOM"}}'),
        ])
        mgr.client = fake
        state_path = mgr.save_state_dir / "m.gguf.default.bin"
        with pytest.raises(RuntimeError) as exc:
            await mgr._perform_slot_action("save", 19500, state_path)
        assert not isinstance(exc.value, server.EngineSlotError)
        assert len(fake.calls) == 1  # >=500 break: no further probing
        assert "failed across all slot endpoints" in str(exc.value)

    async def test_slot_action_forwards_engine_status_verbatim(self, mgr):
        # The loader does NOT infer a status: it forwards the engine's own 4xx.
        # A structured refusal the engine returned as 409 must surface as 409.
        fake = _FakeSlotClient([
            _FakeSlotResponse(409, '{"error":{"code":"kv_capacity_exceeded",'
                                   '"message":"does not fit the free KV capacity",'
                                   '"type":"invalid_request_error"}}'),
        ])
        mgr.client = fake
        state_path = mgr.save_state_dir / "m.gguf.default.bin"
        with pytest.raises(server.EngineSlotError) as exc:
            await mgr._perform_slot_action("restore", 19500, state_path)
        assert exc.value.status_code == 409  # engine's status, forwarded verbatim

    async def test_save_state_surfaces_engine_refusal_as_400(self, mgr):
        # End-to-end: the caller must turn a structured engine refusal into a
        # clean 400 carrying the engine's message, NOT a 500.
        from fastapi import HTTPException
        fake = _FakeSlotClient([
            _FakeSlotResponse(400, '{"error":{"code":"slot_save_failed",'
                                   '"message":"slot holds no retained session",'
                                   '"type":"invalid_request_error"}}'),
        ])
        mgr.client = fake
        with pytest.raises(HTTPException) as exc:
            await mgr.save_state("m.gguf", "default")
        assert exc.value.status_code == 400
        assert exc.value.detail == "slot holds no retained session"
        assert len(fake.calls) == 1

    async def test_save_state_all_404_still_returns_500(self, mgr):
        # Unsupported-shape path is unchanged: still a 500.
        from fastapi import HTTPException
        fake = _FakeSlotClient([_FakeSlotResponse(404, "") for _ in range(3)])
        mgr.client = fake
        with pytest.raises(HTTPException) as exc:
            await mgr.save_state("m.gguf", "default")
        assert exc.value.status_code == 500


# ===========================================================================
# Model-ID resolution: editable `name` is the retrieval key, gguf_name is NOT an alias
# ===========================================================================

def _make_resolution_manager(tmp_path):
    """Two models sharing the SAME GGUF internal name but DIFFERENT display names.

    This reproduces the original collision bug: two quants of the same base model
    (e.g. "Qwen3.8-27B") read the identical ``general.name`` from their GGUF bytes,
    so ``gguf_name`` collides while the user-editable ``name`` stays distinct.
    """
    cfg = build_cfg_local(tmp_path)
    mgr = ModelManager(cfg)
    # Both files embed the same internal name "Qwen3.8-27B" in their GGUF metadata.
    gb.write_gguf(mgr.root_dir / "qwen-a.gguf", name="Qwen3.8-27B", max_ctx=4096)
    gb.write_gguf(mgr.root_dir / "qwen-b.gguf", name="Qwen3.8-27B", max_ctx=8192)
    mgr.scan()
    # scan() promotes the shared gguf_name to display name; force distinct names so we
    # exercise resolution by the editable `name` (the retrieval key).
    mgr.models["qwen-a.gguf"].name = "Qwen A"
    mgr.models["qwen-b.gguf"].name = "Qwen B"
    return mgr


class TestModelIdResolution:
    """Locks in the new rule: resolution is by filename/stem or editable `name`,
    and the shared internal gguf_name must NOT act as a request alias."""

    async def test_resolve_by_editable_name_is_distinct(self, tmp_path):
        mgr = _make_resolution_manager(tmp_path)
        # Both models genuinely share the same gguf_name (the collision precondition).
        assert mgr.models["qwen-a.gguf"].gguf_name == "Qwen3.8-27B"
        assert mgr.models["qwen-b.gguf"].gguf_name == "Qwen3.8-27B"

        # Requesting each by its editable `name` resolves to the CORRECT distinct model.
        assert await mgr.resolve_model_id("Qwen A") == "qwen-a.gguf"
        assert await mgr.resolve_model_id("Qwen B") == "qwen-b.gguf"

    async def test_resolve_by_filename_still_works(self, tmp_path):
        mgr = _make_resolution_manager(tmp_path)
        # Exact filename (registry key).
        assert await mgr.resolve_model_id("qwen-a.gguf") == "qwen-a.gguf"
        assert await mgr.resolve_model_id("qwen-b.gguf") == "qwen-b.gguf"
        # Stem / full-id fallback.
        assert await mgr.resolve_model_id("qwen-a") == "qwen-a.gguf"
        assert await mgr.resolve_model_id("QWEN-B.GGUF") == "qwen-b.gguf"

    async def test_gguf_name_is_not_a_request_alias(self, tmp_path):
        """Regression: the shared internal gguf_name must NOT resolve a request.

        With two models sharing gguf_name="Qwen3.8-27B", requesting that string used to
        silently pick one of them (cross-model collision). It must now fall through to
        the fallback logic (no loaded/default model -> None), never to a specific model.
        """
        mgr = _make_resolution_manager(tmp_path)
        assert await mgr.resolve_model_id("Qwen3.8-27B") is None

    async def test_name_resolution_case_insensitive(self, tmp_path):
        mgr = _make_resolution_manager(tmp_path)
        assert await mgr.resolve_model_id("qwen a") == "qwen-a.gguf"
        assert await mgr.resolve_model_id("QWEN B") == "qwen-b.gguf"

    async def test_update_config_rejects_duplicate_name(self, tmp_path):
        """Setting a `name` that duplicates another model's `name` must be rejected."""
        mgr = _make_resolution_manager(tmp_path)
        new_cfg = ModelConfig(name="Qwen B")  # already used by qwen-b.gguf
        with pytest.raises(ValueError, match="already used"):
            await mgr.update_config("qwen-a.gguf", new_cfg)

    async def test_update_config_rejects_duplicate_name_case_insensitive(self, tmp_path):
        mgr = _make_resolution_manager(tmp_path)
        new_cfg = ModelConfig(name="qwen b")  # case-insensitive duplicate of "Qwen B"
        with pytest.raises(ValueError, match="already used"):
            await mgr.update_config("qwen-a.gguf", new_cfg)

    async def test_update_config_allows_unique_name(self, tmp_path):
        """The normal (non-colliding) case must still work and persist the new name."""
        mgr = _make_resolution_manager(tmp_path)
        new_cfg = ModelConfig(name="Qwen A Renamed")
        result = await mgr.update_config("qwen-a.gguf", new_cfg)
        assert result.name == "Qwen A Renamed"
        assert mgr.models["qwen-a.gguf"].name == "Qwen A Renamed"
        # And it is now resolvable by the new name.
        assert await mgr.resolve_model_id("Qwen A Renamed") == "qwen-a.gguf"

    async def test_update_config_allows_renaming_to_self(self, tmp_path):
        """Re-saving a model's own current name is not a collision (only OTHER models)."""
        mgr = _make_resolution_manager(tmp_path)
        new_cfg = ModelConfig(name="Qwen A")  # same as its own current name
        result = await mgr.update_config("qwen-a.gguf", new_cfg)
        assert result.name == "Qwen A"

    async def test_scan_disambiguates_colliding_promoted_names(self, tmp_path):
        """When scan promotes a shared gguf_name to display name, names stay unique."""
        cfg = build_cfg_local(tmp_path)
        mgr = ModelManager(cfg)
        gb.write_gguf(mgr.root_dir / "qwen-a.gguf", name="Qwen3.8-27B", max_ctx=4096)
        gb.write_gguf(mgr.root_dir / "qwen-b.gguf", name="Qwen3.8-27B", max_ctx=8192)
        mgr.scan()

        first_names = [mgr.models["qwen-a.gguf"].name, mgr.models["qwen-b.gguf"].name]
        # Names must be unique (case-insensitive) even though gguf_name is shared.
        assert len({n.lower() for n in first_names}) == 2
        # The first model keeps the clean promoted name; the second is disambiguated.
        assert mgr.models["qwen-a.gguf"].name == "Qwen3.8-27B"
        assert mgr.models["qwen-b.gguf"].name != "Qwen3.8-27B"
        # A re-scan must be deterministic: identical names, no drift on the second pass.
        mgr.scan()
        second_names = [mgr.models["qwen-a.gguf"].name, mgr.models["qwen-b.gguf"].name]
        assert first_names == second_names
        # Both still carry the shared internal gguf_name (display-only metadata).
        assert mgr.models["qwen-a.gguf"].gguf_name == "Qwen3.8-27B"
        assert mgr.models["qwen-b.gguf"].gguf_name == "Qwen3.8-27B"

    async def test_scan_empty_metadata_name_falls_back_to_bare_stem(self, tmp_path):
        """A GGUF with NO general.name gets its display name set to the bare filename stem
        (NOT 'stem (stem)') when no other model uses that stem."""
        cfg = build_cfg_local(tmp_path)
        mgr = ModelManager(cfg)
        # name=None -> write_gguf omits the general.name key entirely.
        gb.write_gguf(mgr.root_dir / "nameless-a.gguf", name=None, max_ctx=4096)
        gb.write_gguf(mgr.root_dir / "nameless-b.gguf", name=None, max_ctx=8192)
        mgr.scan()

        # Each nameless model keeps its bare distinct stem as the display name.
        assert mgr.models["nameless-a.gguf"].name == "nameless-a"
        assert mgr.models["nameless-b.gguf"].name == "nameless-b"
        # No spurious disambiguation suffix was appended to either.
        assert "(nameless-a)" not in mgr.models["nameless-a.gguf"].name
        assert "(nameless-b)" not in mgr.models["nameless-b.gguf"].name

    async def test_single_model_fallback_still_works(self, tmp_path):
        """The bottom-of-function fallback (single model) is unchanged."""
        cfg = build_cfg_local(tmp_path)
        mgr = ModelManager(cfg)
        gb.write_gguf(mgr.root_dir / "only.gguf", name="Solo", max_ctx=4096)
        mgr.scan()
        # Unmatched request with exactly one registered model -> that model.
        assert await mgr.resolve_model_id("does-not-exist") == "only.gguf"


# ===========================================================================
# mmproj pairing: explicit full path set via update_config must be loaded at launch
# ===========================================================================

def _make_mmproj_manager(tmp_path):
    """One model gguf in the root dir and an mmproj in a SEPARATE subdirectory.

    The target mmproj is deliberately NOT a sibling of the model (it lives in its
    own subdir), and a decoy mmproj sits in a SECOND subdir so that:
      - rule 2 (sibling match) finds no mmproj in the model's own dir, and
      - rule 3 (single-mmproj-in-root fallback) does not fire (two mmprojs total).
    This isolates the explicit-full-path resolution path from every auto-pairing
    shortcut.
    """
    cfg = build_cfg_local(tmp_path)
    mgr = ModelManager(cfg)
    model_p = mgr.root_dir / "vision-model.gguf"
    gb.write_gguf(model_p, name="VisionModel", max_ctx=4096)
    # Target mmproj in its own subdir -> not a sibling of the model.
    sub = mgr.root_dir / "projectors"
    sub.mkdir(parents=True, exist_ok=True)
    mmproj_p = sub / "vision-model-mmproj.gguf"
    gb.write_gguf(mmproj_p, name="ClipProj", max_ctx=None)
    # Decoy mmproj in a separate subdir -> keeps len(mmproj_paths) > 1 so rule 3 skips.
    decoy_sub = mgr.root_dir / "other"
    decoy_sub.mkdir(parents=True, exist_ok=True)
    decoy_p = decoy_sub / "decoy-mmproj.gguf"
    gb.write_gguf(decoy_p, name="DecoyProj", max_ctx=None)
    mgr.scan()
    return mgr, "vision-model.gguf", model_p, mmproj_p


class TestMmprojPairingUpdateConfig:
    """Regression: an explicitly-set vision (mmproj) full path must be loaded at launch.

    update_config() previously persisted the new sidecar but never re-ran the
    mmproj pairing, so self.mmproj_paths[mid] stayed empty and --mmproj was
    silently dropped from the launch args.
    """

    async def test_explicit_full_path_paired_and_in_launch_args(self, tmp_path):
        mgr, mid, model_p, mmproj_p = _make_mmproj_manager(tmp_path)
        # Precondition: scan() did NOT auto-pair (mmproj is not a sibling).
        assert mid not in mgr.mmproj_paths

        new_cfg = ModelConfig(name="VisionModel", use_mmproj=True,
                              mmproj_file=str(mmproj_p))
        await mgr.update_config(mid, new_cfg)

        # The dict entry must resolve to the EXACT explicit file.
        assert Path(mgr.mmproj_paths[mid]) == mmproj_p

        # And the resulting launch args include --mmproj pointing at it.
        argv = new_cfg.to_launch_args(
            model_p, 9001, mgr.default_args,
            mmproj_full_path=mgr.mmproj_paths.get(mid),
        )
        assert "--mmproj" in argv
        assert str(mmproj_p) in argv

    async def test_nonexistent_mmproj_path_drops_pairing(self, tmp_path):
        mgr, mid, model_p, _ = _make_mmproj_manager(tmp_path)
        # First establish a valid pairing, then clear it to a bad path.
        good_cfg = ModelConfig(name="VisionModel", use_mmproj=True,
                               mmproj_file=str(mgr.root_dir / "projectors" / "vision-model-mmproj.gguf"))
        await mgr.update_config(mid, good_cfg)
        assert mid in mgr.mmproj_paths

        # Now point at a non-existent path with no sibling fallback available.
        bad_cfg = ModelConfig(name="VisionModel", use_mmproj=True,
                              mmproj_file=str(mgr.root_dir / "does-not-exist-mmproj.gguf"))
        await mgr.update_config(mid, bad_cfg)

        # Stale entry removed; launch args must NOT contain --mmproj.
        assert mid not in mgr.mmproj_paths
        argv = bad_cfg.to_launch_args(
            model_p, 9001, mgr.default_args,
            mmproj_full_path=mgr.mmproj_paths.get(mid),
        )
        assert "--mmproj" not in argv

    async def test_scan_still_auto_pairs_single_sibling(self, tmp_path):
        """Guards the _pair_mmproj refactor: scan() auto-pairs a single sibling."""
        cfg = build_cfg_local(tmp_path)
        mgr = ModelManager(cfg)
        gb.write_gguf(mgr.root_dir / "sib-model.gguf", name="SibModel", max_ctx=4096)
        mmproj_p = mgr.root_dir / "sib-model-mmproj.gguf"
        gb.write_gguf(mmproj_p, name="SibProj", max_ctx=None)
        mgr.scan()

        # Single sibling mmproj is auto-paired and recorded in the config.
        assert Path(mgr.mmproj_paths["sib-model.gguf"]) == mmproj_p
        assert mgr.models["sib-model.gguf"].mmproj_file == "sib-model-mmproj.gguf"

    async def test_filename_only_fallback_via_update_config(self, tmp_path):
        """A bare filename in mmproj_file resolves via the model-dir/root fallback.

        The target mmproj lives in a subdir (NOT a sibling), but its basename is
        resolvable because we also place a copy at the root; update_config must pair
        it and include --mmproj in the launch args.
        """
        mgr, mid, model_p, _ = _make_mmproj_manager(tmp_path)
        # Precondition: scan() did NOT auto-pair (no sibling, two mmprojs total).
        assert mid not in mgr.mmproj_paths

        # Place a resolvable copy of the target at the root so the filename-only
        # fallback (root lookup) can find it.
        root_mmproj = mgr.root_dir / "vision-model-mmproj.gguf"
        gb.write_gguf(root_mmproj, name="ClipProj", max_ctx=None)

        # Set mmproj_file to JUST a filename (no directory component).
        new_cfg = ModelConfig(name="VisionModel", use_mmproj=True,
                              mmproj_file="vision-model-mmproj.gguf")
        await mgr.update_config(mid, new_cfg)

        # Paired via the root fallback and recorded in the dict.
        assert Path(mgr.mmproj_paths[mid]) == root_mmproj

        argv = new_cfg.to_launch_args(
            model_p, 9001, mgr.default_args,
            mmproj_full_path=mgr.mmproj_paths.get(mid),
        )
        assert "--mmproj" in argv
        assert str(root_mmproj) in argv

    async def test_auto_fill_persisted_to_sidecar(self, tmp_path):
        """An auto-paired (empty) mmproj_file must be written to the sidecar.

        Start from a model scan() did NOT auto-pair, call update_config with
        mmproj_file left empty but where a valid pairing still resolves (via the
        filename fallback against a root copy of the target), then RELOAD the
        sidecar JSON and assert the saved value reflects the paired name — proving
        save() ran AFTER the fill.
        """
        mgr, mid, model_p, _ = _make_mmproj_manager(tmp_path)
        # Precondition: scan() did NOT auto-pair (no sibling; two mmprojs total).
        assert mid not in mgr.mmproj_paths

        sidecar = model_p.with_suffix(model_p.suffix + ".json")

        # Provide a resolvable copy of the target at the root so an EMPTY mmproj_file
        # still resolves through _pair_mmproj's filename fallback (root lookup).
        root_mmproj = mgr.root_dir / "vision-model-mmproj.gguf"
        gb.write_gguf(root_mmproj, name="ClipProj", max_ctx=None)

        # Leave mmproj_file empty; update_config must auto-fill it from the pairing.
        empty_cfg = ModelConfig(name="VisionModel", use_mmproj=True, mmproj_file="")
        await mgr.update_config(mid, empty_cfg)

        # The in-memory config was auto-filled BEFORE save().
        assert empty_cfg.mmproj_file == "vision-model-mmproj.gguf"
        # And the sidecar on disk now reflects the paired value (save ran after fill).
        data = json.loads(sidecar.read_text())
        assert data["mmproj_file"] == "vision-model-mmproj.gguf"
