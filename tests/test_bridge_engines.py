"""
Unit tests for the config-driven engine bridge adapter (bridge_adapter.py) and the
bridge-aware paths in server.py. No GPU, no subprocess.

Run with:  pytest tests/test_bridge_engines.py -v

These tests prove the three hard constraints:
  1. The llama.cpp path is byte-identical (``_launch_llama`` reproduces
     ``cfg.to_launch_args(...)`` exactly and returns ``(argv, None, None)``).
  2. The user's engine JSON is never mutated (``derive_config`` reads it
     read-only and writes only to ``<autoloader>/temp/strata/<model_id>.json``).
  3. A bridge launch is data-driven: ``_launch_bridge`` renders the engine's own argv
     template, so a second engine needs config only — no new code path.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
import yaml

import server
from server import ModelManager, ModelConfig, _DEFAULT_ARGV
from bridge_adapter import derive_config, _launch_llama, _launch_bridge


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _make_cfg(overrides: dict | None = None) -> dict:
    """Build a minimal config dict suitable for ModelManager construction."""
    cfg = {
        "models": {
            "root_dir": "",
            "save_state_dir": "",
            "idle_timeout_seconds": 300,
            "max_loaded_models": 2,
            "auto_save_state": False,
            # Hermetic: profiling never shells out to nvidia-smi in these tests.
            "occupancy_profiles": False,
        },
        "llama_server": {
            "binary": "llama-server",
            "backends_dir": "./backends",
            "selected_backend": "",
            "default_args": "",
        },
        "launcher": {
            "host": "127.0.0.1",
            "port": 9123,
            "base_port": 9001,
        },
        "gpu": {"poll_interval_seconds": 2},
    }
    if overrides:
        for section, vals in overrides.items():
            if section in cfg:
                cfg[section].update(vals)
            else:
                cfg[section] = vals
    return cfg


def _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir) -> ModelManager:
    """Build a ModelManager with an ``engines.strata`` entry pointing at temp dirs.

    The entry mirrors what the legacy ``strata:`` section migrates to, but is written
    in the new shape so the tests exercise the registry itself rather than the
    migration path. The interpreter and serve script are created as empty files: boot
    validation checks they EXIST (and only ever warns), and the add endpoint rejects an
    engine flagged ``_errors``, so the happy-path fixtures must be valid. They are never
    executed — no subprocess in these tests.
    """
    (engine_dir / ".venv").mkdir(parents=True, exist_ok=True)
    (engine_dir / ".venv" / "python.exe").write_bytes(b"")
    (engine_dir / "serve").mkdir(parents=True, exist_ok=True)
    (engine_dir / "serve" / "server.py").write_text("", encoding="utf-8")
    cfg = _make_cfg({
        "models": {"root_dir": str(models_dir), "save_state_dir": str(models_dir / "states")},
        "engines": {
            "strata": {
                "enabled": True,
                "label": "Strata",
                "interpreter": str(engine_dir / ".venv" / "python.exe"),
                "serve_script": str(engine_dir / "serve" / "server.py"),
                "cwd": str(engine_dir),
                "argv": list(_DEFAULT_ARGV),   # a real engine config must supply its own argv
                "derive_config": True,
                "config_overlay": {"cors_origins": ["*"], "lazy_load": False, "idle_unload_s": 0},
                "config_overlay_dynamic": {"aliases": ["{model_id}"]},
                "env_scrub": ["STRATA_API_KEY", "STRATA_ALLOWED_HOSTS"],
                "min_free_vram_flag": "--min-free-vram-mib",
                "config_key": "exe",
                "configs_dir": str(engine_dir),
                "cards_dir": str(cards_dir),
                "ready_timeout_seconds": 600,
            },
        },
    })
    return ModelManager(cfg)


def _write_engine_config(engine_dir: Path, name: str, payload: dict) -> Path:
    p = engine_dir / f"{name}.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# _launch_bridge: golden argv
# ---------------------------------------------------------------------------

def test_launch_bridge_golden_argv(tmp_path):
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    _write_engine_config(engine_dir, "strata-coder-iq1_m", {"exe": "strata.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.temp_dir = tmp_path / "temp"          # isolate derived-config writes
    mgr.scan()

    mid = "strata-coder-iq1_m"
    assert mid in mgr.models
    card = mgr.models[mid]
    card.min_free_vram_mib = 40960

    argv, cwd, env = _launch_bridge(mgr, card, "strata", mid, 9007)
    expected = [
        str(engine_dir / ".venv" / "python.exe"),
        str(engine_dir / "serve" / "server.py"),
        "--engine", "strata",
        "--config", str(mgr.temp_dir / "strata" / f"{mid}.json"),
        "--port", "9007",
        "--host", "127.0.0.1",
        "--min-free-vram-mib", "40960",
    ]
    assert argv == expected
    assert cwd == Path(str(engine_dir))
    assert env is not None
    assert (mgr.temp_dir / "strata" / f"{mid}.json").exists()


def test_launch_bridge_no_vram_flag_and_extra_args(tmp_path):
    """min_free_vram_mib == 0 → no --min-free-vram-mib; extra_args appended verbatim."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    _write_engine_config(engine_dir, "card", {"exe": "s.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.temp_dir = tmp_path / "temp"
    mgr.scan()
    card = mgr.models["card"]
    card.extra_args = ["--temperature", "0.2"]
    argv, cwd, env = _launch_bridge(mgr, card, "strata", "card", 9010)
    assert "--min-free-vram-mib" not in argv
    assert argv[-2:] == ["--temperature", "0.2"]


# ---------------------------------------------------------------------------
# derive_config: no mutation + overlay
# ---------------------------------------------------------------------------

def test_derive_config_no_mutation_and_overlay(tmp_path):
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    src = _write_engine_config(
        engine_dir, "my-model",
        {"exe": "strata.exe", "gpu": [0, 1], "args": ["--foo"],
         "port": 8080, "model_name": "M"})
    out = engine_dir / "out" / "derived.json"
    before = _sha256(src)
    derive_config(src, out, {
        "aliases": ["my-model"],
        "cors_origins": ["*"],
        "lazy_load": False,
        "idle_unload_s": 0,
    })
    after = _sha256(src)
    assert before == after, "derive_config must never mutate the source"
    data = json.loads(out.read_text(encoding="utf-8"))
    # overlaid keys
    assert data["aliases"] == ["my-model"]
    assert data["cors_origins"] == ["*"]
    assert data["lazy_load"] is False
    assert data["idle_unload_s"] == 0
    # untouched keys
    assert data["exe"] == "strata.exe"
    assert data["gpu"] == [0, 1]
    assert data["args"] == ["--foo"]
    assert data["port"] == 8080
    assert data["model_name"] == "M"


def test_derive_config_creates_parent(tmp_path):
    """out_path.parent.mkdir(parents=True, exist_ok=True) is called (nested path)."""
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    src = _write_engine_config(engine_dir, "m", {"exe": "s.exe"})
    out = tmp_path / "a" / "b" / "c" / "derived.json"
    derive_config(src, out, {"aliases": ["m"]})
    assert out.exists()


# ---------------------------------------------------------------------------
# _launch_llama: byte-identical argv + (argv, None, None)
# ---------------------------------------------------------------------------

def test_launch_llama_byte_identical(tmp_path):
    models_dir = tmp_path / "models"; models_dir.mkdir()
    (models_dir / "model-a.gguf").write_bytes(b"GGUF_HEADER")
    cfg = _make_cfg({"models": {"root_dir": str(models_dir),
                                "save_state_dir": str(models_dir / "states")}})
    mgr = ModelManager(cfg)
    mgr.scan()
    mid = "model-a.gguf"
    card = mgr.models[mid]
    mmproj_p = mgr.mmproj_paths.get(mid)
    expected_argv = [mgr.resolve_binary(card)] + card.to_launch_args(
        mgr.gguf_paths[mid], 9005, mgr.default_args,
        mmproj_full_path=mmproj_p, slot_save_dir=mgr.save_state_dir, model_id=mid)
    argv, cwd, env = _launch_llama(mgr, card, mid, mgr.gguf_paths[mid], 9005)
    assert argv == expected_argv, "llama argv must be byte-identical to today's"
    assert cwd is None
    assert env is None


# ---------------------------------------------------------------------------
# _launch_bridge: env scrub
# ---------------------------------------------------------------------------

def test_launch_bridge_env_scrub(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    _write_engine_config(engine_dir, "card", {"exe": "s.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.temp_dir = tmp_path / "temp"
    mgr.scan()
    monkeypatch.setenv("STRATA_API_KEY", "secret")
    monkeypatch.setenv("STRATA_ALLOWED_HOSTS", "evil.example")
    monkeypatch.setenv("PATH", "C:\\keep-me")
    argv, cwd, env = _launch_bridge(mgr, mgr.models["card"], "strata", "card", 9007)
    assert "STRATA_API_KEY" not in env
    assert "STRATA_ALLOWED_HOSTS" not in env
    assert env.get("PATH") == "C:\\keep-me"


def test_launch_bridge_no_env_scrub_inherits(tmp_path):
    """env_scrub absent ⇒ env is None (child inherits the full parent env)."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    _write_engine_config(engine_dir, "card", {"exe": "s.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.temp_dir = tmp_path / "temp"
    # Drop the scrub list so this engine inherits the environment untouched.
    mgr.engines["strata"].pop("env_scrub", None)
    mgr.scan()
    argv, cwd, env = _launch_bridge(mgr, mgr.models["card"], "strata", "card", 9008)
    assert env is None


def test_legacy_strata_card_dir_still_registers(tmp_path, monkeypatch):
    """A pre-registry card in ./strata_cards (old shape: strata_config, no engine) still
    shows up read-only after the refactor — and a scan never writes back to it."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    _write_engine_config(engine_dir, "legacy-model", {"exe": "s.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    # LEGACY_CARDS_DIRS is the relative "./strata_cards" — resolve it against tmp_path.
    legacy_dir = tmp_path / "strata_cards"; legacy_dir.mkdir()
    legacy_card = legacy_dir / "legacy-model.json"
    legacy_card.write_text(json.dumps({"strata_config": str(engine_dir / "legacy-model.json")}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)   # so the relative "./strata_cards" resolves to tmp_path
    mgr.scan()
    mid = "legacy-model"
    assert mid in mgr.models
    assert mgr.models[mid].engine == "strata"
    # The legacy card file is read-only: a rescan must not rewrite it into the new shape.
    before = legacy_card.read_text(encoding="utf-8")
    mgr.scan()
    assert legacy_card.read_text(encoding="utf-8") == before


# ---------------------------------------------------------------------------
# _scan_bridge_cards: idempotence / collision / skip rules
# ---------------------------------------------------------------------------

def test_scan_engine_cards_idempotent(tmp_path):
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    _write_engine_config(engine_dir, "strata-coder-iq1_m",
                         {"exe": "s.exe", "model_name": "C"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    # id is derived from model_name (spaces→dashes); engine_config stays the config-file path.
    mid = "C"
    cfg_path = str(engine_dir / "strata-coder-iq1_m.json")
    assert mid in mgr.models
    assert mgr.models[mid].engine == "strata"
    assert mgr.models[mid].engine_config == cfg_path
    assert mgr.models[mid].name == "C"
    # Idempotent rescan: strata id stable, config unchanged, no duplication.
    mgr.scan()
    assert mid in mgr.models
    assert mgr.models[mid].engine_config == cfg_path
    assert mgr.models[mid].engine == "strata"


def test_scan_strata_card_skip_rules(tmp_path):
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    _write_engine_config(engine_dir, "good", {"exe": "s.exe"})
    # Without "exe" → not an engine config → skipped.
    _write_engine_config(engine_dir, "no-exe", {"model_name": "NoExe"})
    # *.shared-settings.json → skipped even if it has "exe".
    (engine_dir / "foo.shared-settings.json").write_text(json.dumps({"exe": "x.exe"}))
    # Bad JSON → warned, not fatal.
    (engine_dir / "broken.json").write_text("{ not valid json")
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    assert "good" in mgr.models
    assert "no-exe" not in mgr.models
    assert "foo" not in mgr.models
    assert "broken" not in mgr.models


def test_scan_strata_card_collision_gguf_wins(tmp_path):
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    # gguf id "clash.gguf" == strata config stem "clash.gguf" (file clash.gguf.json).
    (models_dir / "clash.gguf").write_bytes(b"GGUF_HEADER")
    _write_engine_config(engine_dir, "clash.gguf", {"exe": "s.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    assert "clash.gguf" in mgr.models
    assert mgr.models["clash.gguf"].engine == "llama", "a gguf card of the same id must win"


def test_scan_engine_inert_without_section(tmp_path):
    """No strata: section → _scan_bridge_cards is a no-op (feature inert)."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    (models_dir / "model-a.gguf").write_bytes(b"GGUF_HEADER")
    cfg = _make_cfg({"models": {"root_dir": str(models_dir),
                                "save_state_dir": str(models_dir / "states")}})
    mgr = ModelManager(cfg)
    mgr.scan()
    assert list(mgr.models.keys()) == ["model-a.gguf"]
    assert mgr.engines == {}


# ---------------------------------------------------------------------------
# update_config: strata-aware save (no mutation of the user's JSON)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_update_config_strata_writes_card(tmp_path):
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    src = _write_engine_config(engine_dir, "card", {"exe": "s.exe"})
    src_hash = _sha256(src)
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    mid = "card"
    cfg = mgr.models[mid]
    cfg.pinned = True
    await mgr.update_config(mid, cfg)
    # card overlay written to cards_dir
    card_path = cards_dir / f"{mid}.json"
    assert card_path.exists()
    data = json.loads(card_path.read_text())
    assert data["pinned"] is True
    assert data["engine_config"] == str(src)   # self-describing card
    # DELIBERATE REVERSAL: cards now record the engine too. Previously "engine" was
    # derived at scan time and never written, so a card could not say which engine it
    # belonged to once multiple engines were configured.
    assert data["engine"] == "strata"
    # user's strata JSON untouched
    assert _sha256(src) == src_hash
    # in-memory config updated
    assert mgr.models[mid].pinned is True


# ---------------------------------------------------------------------------
# save_engine_card / save
# ---------------------------------------------------------------------------

def test_save_engine_card_only_editable_fields(tmp_path):
    card_path = tmp_path / "cards" / "my-card.json"
    card_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = ModelConfig.default_for(Path("my-card.json"))
    cfg.name = "My Card"
    cfg.pinned = True
    cfg.default = True
    cfg.tags = ["strata", "coder"]
    cfg.min_free_vram_mib = 40960
    cfg.extra_args = ["--foo", "bar"]
    cfg.engine = "strata"
    cfg.engine_config = "C:\\strata\\my-card.json"
    cfg.save_engine_card(card_path)
    data = json.loads(card_path.read_text())
    assert data == {
        "name": "My Card",
        "description": "",
        "pinned": True,
        "default": True,
        "tags": ["strata", "coder"],
        "min_free_vram_mib": 40960,
        "extra_args": ["--foo", "bar"],
        # User-chosen type pin. Empty = follow auto-detection (which defaults to text for
        # a bridge card, since no engine config today is anything but a text server).
        "type_override": "",
        # Self-describing card: the engine name and config path are both recorded so a
        # rescan can re-register a user-added card without configs_dir.
        "engine": "strata",
        "engine_config": "C:\\strata\\my-card.json",
        # Auto-measured occupancy profiles live in the card too; a card edit must
        # never drop them.
        "occupancy_profiles": {},
    }


def test_save_gguf_sidecar_unchanged(tmp_path):
    gguf = tmp_path / "model-x.gguf"
    gguf.write_bytes(b"GGUF")
    cfg = ModelConfig.default_for(gguf)
    cfg.name = "X"
    cfg.save(gguf)
    sidecar = gguf.with_suffix(gguf.suffix + ".json")
    assert sidecar.exists()
    data = json.loads(sidecar.read_text())
    assert data["name"] == "X"
    assert "engine" in data      # asdict carries every field (gguf sidecar is full config)
    assert "ctx_size" in data


# ---------------------------------------------------------------------------
# POST /v1/models/strata (WebUI add flow) — endpoint driven directly so the
# status codes are asserted without the TestClient portal loop.
# ---------------------------------------------------------------------------

def _use_manager(monkeypatch, mgr: ModelManager) -> None:
    """Point the module-level global the endpoint closes over at ``mgr``."""
    monkeypatch.setattr(server, "manager", mgr)


async def test_add_strata_card_registers_and_persists_across_scan(tmp_path, monkeypatch):
    """Add → card file written → rescan keeps it (user-added cards persist)."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    # Engine config OUTSIDE configs_dir: only the card file can re-register it.
    extra = tmp_path / "extra"; extra.mkdir()
    src = _write_engine_config(extra, "added", {"exe": "s.exe", "model_name": "Added Model"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    assert "added" not in mgr.models
    _use_manager(monkeypatch, mgr)

    res = await server.add_strata_card_ep(server.StrataCardCreate(strata_config=str(src)))
    assert res == {"id": "Added-Model"}   # id derived from model_name, not the config stem
    card = json.loads((cards_dir / "added.json").read_text(encoding="utf-8"))  # file keyed by config stem
    assert card["engine_config"] == str(src)
    assert card["name"] == "Added Model"        # defaults to the engine's model_name

    mgr.scan()
    cfg = mgr.models["Added-Model"]
    assert cfg.engine == "strata"
    assert cfg.engine_config == str(src)
    assert cfg.name == "Added Model"

    payload = {p["id"]: p for p in await mgr.list_models()}["Added-Model"]
    assert payload["engine"] == "strata"
    assert payload["engine_config"] == str(src)
    assert payload["min_free_vram_mib"] == 0
    assert payload["extra_args"] == []
    assert payload["resolved_binary"] == ""     # no llama binary for strata


async def test_add_strata_card_name_override(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    extra = tmp_path / "extra"; extra.mkdir()
    src = _write_engine_config(extra, "custom", {"exe": "s.exe", "model_name": "From Config"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    _use_manager(monkeypatch, mgr)

    res = await server.add_strata_card_ep(
        server.StrataCardCreate(strata_config=str(src), name="User Chosen"))
    assert res == {"id": "User-Chosen"}   # id derived from the overridden name, not the config stem
    assert mgr.models["User-Chosen"].name == "User Chosen"
    card = json.loads((cards_dir / "custom.json").read_text(encoding="utf-8"))  # file keyed by config stem
    assert card["name"] == "User Chosen"


def test_discovered_card_leaves_no_orphan_file(tmp_path):
    """No auto-seed: deleting a configs_dir entry removes the card AND writes no file."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    src = _write_engine_config(engine_dir, "disc", {"exe": "s.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    assert "disc" in mgr.models
    assert not (cards_dir / "disc.json").exists(), "scan must not auto-seed card files"

    src.unlink()
    mgr.scan()
    assert "disc" not in mgr.models


def test_card_overlay_cannot_flip_engine(tmp_path):
    """Overlay is applied FIRST; engine/strata_config/auto_save_state are forced after."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    src = _write_engine_config(engine_dir, "flip", {"exe": "s.exe"})
    (cards_dir / "flip.json").write_text(json.dumps({
        "engine": "llama",
        "engine_config": "D:\\bogus\\flip.json",
        "auto_save_state": True,
        "pinned": True,
    }), encoding="utf-8")
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    cfg = mgr.models["flip"]
    assert cfg.engine == "strata"
    assert cfg.engine_config == str(src)
    assert cfg.auto_save_state is False
    assert cfg.pinned is True           # editable overlay fields still apply


async def test_add_strata_card_invalid_config_400(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    extra = tmp_path / "extra"; extra.mkdir()
    no_exe = _write_engine_config(extra, "bad", {"model_name": "NoExe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    _use_manager(monkeypatch, mgr)

    with pytest.raises(HTTPException) as ei_no_exe:
        await server.add_strata_card_ep(server.StrataCardCreate(strata_config=str(no_exe)))
    assert ei_no_exe.value.status_code == 400
    assert not (cards_dir / "bad.json").exists()

    with pytest.raises(HTTPException) as ei_missing:
        await server.add_strata_card_ep(
            server.StrataCardCreate(strata_config=str(extra / "nope.json")))
    assert ei_missing.value.status_code == 400
    assert "bad" not in mgr.models and "nope" not in mgr.models


async def test_add_strata_card_id_collision_409(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    src = _write_engine_config(engine_dir, "dup", {"exe": "s.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    assert "dup" in mgr.models           # discovered first
    _use_manager(monkeypatch, mgr)

    with pytest.raises(HTTPException) as ei:
        await server.add_strata_card_ep(server.StrataCardCreate(strata_config=str(src)))
    assert ei.value.status_code == 409
    assert mgr.models["dup"].engine_config == str(src)   # untouched


async def test_list_models_llama_payload_gains_only_defaulted_fields(tmp_path):
    """Byte-identical llama: the payload gains engine/strata_config/min_free_vram_mib/extra_args
    at their defaults; every other key is unchanged."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    (models_dir / "model-a.gguf").write_bytes(b"GGUF_HEADER")
    cfg = _make_cfg({"models": {"root_dir": str(models_dir),
                                "save_state_dir": str(models_dir / "states")}})
    mgr = ModelManager(cfg)
    mgr.scan()
    payload = (await mgr.list_models())[0]

    assert set(payload) == {
        "id", "name", "description", "tags", "default", "pinned", "auto_save_state",
        "backend", "engine", "engine_config", "min_free_vram_mib", "extra_args",
        "resolved_binary", "has_mmproj", "use_mmproj", "mmproj_file",
        "mmproj_resolved", "mmproj_source", "ctx_size",
        "max_ctx_size", "n_gpu_layers", "estimated_vram_mb", "args", "gguf_name",
        "size_mb", "loaded", "ready", "port", "pid", "last_used", "state_path",
        # Classification block (model-type grouping/badging). Added as its own group,
        # after the pre-existing keys, and defaulted like the engine fields above.
        "model_type", "model_type_override", "model_type_label", "arch", "auxiliary",
        # Auto-measured VRAM/RAM occupancy profiles (observational; defaulted to {}).
        "occupancy_profiles",
    }
    assert payload["engine"] == "llama"
    assert payload["engine_config"] == ""
    assert payload["min_free_vram_mib"] == 0
    assert payload["extra_args"] == []
    # untouched llama behaviour
    assert payload["ctx_size"] == 8192
    assert payload["n_gpu_layers"] == 999
    assert payload["has_mmproj"] is False
    # An unparseable 12-byte stub has no readable GGUF header, so it falls back to text
    # with no arch and no override — i.e. classification defaults, it never invents a type.
    assert payload["model_type"] == "text"
    assert payload["model_type_override"] == ""
    assert payload["model_type_label"] == "Text Generation"
    assert payload["arch"] == ""
    assert payload["auxiliary"] is False


# ---------------------------------------------------------------------------
# Engine registry: normalisation, boot validation, generic dispatch
# ---------------------------------------------------------------------------

def _manager_with_engines(overrides: dict, models_dir) -> ModelManager:
    """ModelManager whose only non-default config is ``engines:``."""
    cfg = _make_cfg({"models": {"root_dir": str(models_dir),
                                "save_state_dir": str(models_dir / "states")},
                     "engines": overrides})
    mgr = ModelManager(cfg)
    mgr.temp_dir = models_dir.parent / "temp"
    mgr.temp_dir.mkdir(parents=True, exist_ok=True)
    return mgr


def test_normalize_engines_legacy_strata_section():
    """A pre-registry ``strata:`` section becomes engines.strata with the default argv.

    This is the migration every existing user hits; if it silently changes shape their
    bridge cards stop launching.
    """
    legacy = {
        "enabled": True,
        "root_dir": "N:/work/WD/Strata",
        "venv_python": "N:/work/WD/Strata/.venv/Scripts/python.exe",
        "serve_script": "N:/work/WD/Strata/serve/server.py",
        "configs_dir": "N:/work/WD/Strata",
    }
    engines = server._normalize_engines({"strata": legacy})

    assert set(engines) == {"strata"}
    spec = engines["strata"]
    # old key names are remapped, not dropped
    assert spec["interpreter"] == legacy["venv_python"]
    assert spec["serve_script"] == legacy["serve_script"]
    assert spec["cwd"] == legacy["root_dir"]
    # the behaviour that used to be hardcoded in the launcher is now data
    assert spec["derive_config"] is True
    assert spec["config_overlay_dynamic"] == {"aliases": ["{model_id}"]}
    assert spec["env_scrub"] == ["STRATA_API_KEY", "STRATA_ALLOWED_HOSTS"]
    assert spec["min_free_vram_flag"] == "--min-free-vram-mib"
    assert spec["config_key"] == "exe"
    assert spec["ready_timeout_seconds"] == 600
    assert spec["argv"][0] == "{interpreter}" and spec["argv"][1] == "{serve_script}"
    # the rest of the legacy section is carried over verbatim (per plan §3), so unknown
    # keys a user had are preserved rather than silently dropped
    assert spec["configs_dir"] == legacy["configs_dir"]


def test_normalize_engines_prefers_explicit_engines_section():
    """An explicit ``engines:`` wins; the legacy section is not consulted."""
    out = server._normalize_engines({
        "engines": {"other": {"interpreter": "x", "serve_script": "y"}},
        "strata": {"venv_python": "legacy"},
    })
    assert set(out) == {"other"}
    assert server._normalize_engines({}) == {}


def test_boot_validation_collects_errors_not_raises(tmp_path):
    """A broken engine warns and is flagged, but llama still boots and keeps 120s."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    (models_dir / "model-a.gguf").write_bytes(b"GGUF_HEADER")
    mgr = _manager_with_engines({"strata": {
        "enabled": True, "label": "Strata",
        "interpreter": str(tmp_path / "nope" / "python.exe"),   # does not exist
        "serve_script": "",                                       # not set either
        "config_key": "exe",
    }}, models_dir)
    mgr.scan()

    spec = mgr.engines["strata"]
    assert spec["_errors"], "boot validation must record why the engine is unusable"
    assert "interpreter" in spec["_errors"]
    assert "serve_script" in spec["_errors"]
    # warn-only: llama is fully operational despite the broken engine
    assert "model-a.gguf" in mgr.models
    assert mgr.models["model-a.gguf"].is_llama
    assert mgr.ready_timeout_for("model-a.gguf") == 120.0


def test_unknown_template_token_is_boot_error(tmp_path):
    """A typo'd {token} is caught at boot, not at launch."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    interp = tmp_path / "python.exe"; interp.write_bytes(b"")
    script = tmp_path / "server.py"; script.write_text("", encoding="utf-8")
    mgr = _manager_with_engines({"strata": {
        "enabled": True, "interpreter": str(interp), "serve_script": str(script),
        "argv": ["{serve_script}", "{nope}"], "config_key": "exe",
    }}, models_dir)

    errors = mgr.engines["strata"]["_errors"]
    assert "{nope}" in errors


async def test_bridge_load_missing_interpreter_returns_400(tmp_path):
    """REGRESSION GUARD for the KeyError('venv_python') crash.

    Before the registry, a strata card whose engine config was misconfigured reached
    the launcher, which subscripted the missing key and raised KeyError — a 500 with a
    traceback. It must now be a clean 400 naming the problem.
    """
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    src = _write_engine_config(engine_dir, "card", {"exe": "s.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()

    # Simulate the engine entry losing its interpreter after the card was registered
    # (e.g. the venv was deleted / config edited). Validation flags it...
    mgr.engines["strata"]["interpreter"] = str(engine_dir / "gone" / "python.exe")
    mgr._validate_engines()
    assert mgr.engines["strata"]["_errors"]

    # ...and loading must be a 400, not a KeyError.
    with pytest.raises(HTTPException) as ei:
        await mgr._do_load_model("card")
    assert ei.value.status_code == 400
    assert "misconfigured" in str(ei.value.detail)
    assert "strata" not in mgr.loaded


async def test_bridge_load_unknown_engine_name_returns_400(tmp_path):
    """A card naming an engine that is not in the registry is a 400, not a traceback."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    _write_engine_config(engine_dir, "card", {"exe": "s.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()

    mgr.models["card"].engine = "not-an-engine"
    with pytest.raises(HTTPException) as ei:
        await mgr._do_load_model("card")
    assert ei.value.status_code == 400
    assert "not-an-engine" in str(ei.value.detail)
    assert "not-an-engine" not in mgr.loaded


def test_unknown_engine_in_card_file_is_skipped_with_warning(tmp_path, caplog):
    """A card naming an unregistered engine is ignored, never registered as a llama."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    (engine_dir / ".venv").mkdir(parents=True, exist_ok=True)
    (engine_dir / ".venv" / "python.exe").write_bytes(b"")
    (engine_dir / "serve").mkdir(parents=True, exist_ok=True)
    (engine_dir / "serve" / "server.py").write_text("", encoding="utf-8")
    _write_engine_config(engine_dir, "real", {"exe": "s.exe"})
    (cards_dir / "ghost.json").write_text(json.dumps({
        "engine": "ghost", "engine_config": str(engine_dir / "real.json")}),
        encoding="utf-8")
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)

    with caplog.at_level("WARNING"):
        mgr.scan()

    assert "ghost" not in mgr.models
    assert "real" in mgr.models


def test_launch_bridge_second_engine_config_only(tmp_path):
    """D1: a second engine needs config only — no engine-specific code exists.

    ``acme`` uses a totally different argv shape, no derived config and its own env
    scrub, and is driven by the same _launch_bridge.
    """
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "acme"; engine_dir.mkdir()
    src = _write_engine_config(engine_dir, "acme-model", {"bin": "acme.exe", "name": "A"})
    mgr = _manager_with_engines({
        "acme": {
            "enabled": True, "label": "Acme", "config_key": "bin",
            "argv": ["acme.exe", "run", "--id", "{model_id}", "--cfg", "{derived_config}"],
            "derive_config": False,
            "env_scrub": ["FOO_KEY"],
            "cwd": str(engine_dir),
            "configs_dir": str(engine_dir),   # discovery: any *.json holding "bin"
        },
    }, models_dir)
    mgr.scan()
    card = mgr.models["acme-model"]
    assert card.engine == "acme"
    card.extra_args = ["--verbose"]

    argv, cwd, env = _launch_bridge(mgr, card, "acme", "acme-model", 9200)

    assert argv == ["acme.exe", "run", "--id", "acme-model",
                    "--cfg", str(src), "--verbose"]
    # derive_config: false ⇒ the user's file is passed straight through, nothing written
    assert cwd == engine_dir
    assert env is not None and "FOO_KEY" not in env


# ---------------------------------------------------------------------------
# native-exe engine: validation relaxation + {artifact} token
# ---------------------------------------------------------------------------

def test_validate_engines_native_exe_skips_interpreter(tmp_path):
    """An engine whose argv references neither {interpreter} nor {serve_script} is NOT
    flagged misconfigured (a native .exe needs no interpreter). An engine that DOES
    reference {interpreter} is still required to set it — the relaxation must not
    weaken checking for engines that use those tokens."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    mgr = _manager_with_engines({
        "native": {
            "enabled": True, "label": "Native", "config_key": "artifact",
            "derive_config": False,
            "argv": ["native.exe", "{artifact}", "--port", "{port}"],
        },
    }, models_dir)
    # construction already ran _validate_engines; a native-exe template references neither token
    assert not mgr.engines["native"].get("_errors")

    # an engine that DOES reference {interpreter} is still required to provide it
    mgr.engines["py"] = {
        "enabled": True, "label": "Py", "config_key": "exe", "derive_config": False,
        "argv": ["{interpreter}", "serve.py", "--port", "{port}"],
    }
    mgr._validate_engines()
    assert "interpreter is not set" in mgr.engines["py"]["_errors"]


def test_launch_bridge_artifact_token(tmp_path):
    """A native-exe engine places the per-card artifact path at argv[1] via the {artifact}
    token, sourced from the stub config's config_key value (NInfer's .ninfer)."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "ninfer"; engine_dir.mkdir()
    art = str(engine_dir / "model-a.ninfer")
    _write_engine_config(engine_dir, "model-a", {"artifact": art})
    mgr = _manager_with_engines({
        "ninfer": {
            "enabled": True, "label": "NInfer", "config_key": "artifact",
            "derive_config": False,
            "argv": ["ninfer-serve.exe", "{artifact}", "--port", "{port}",
                     "--model-id", "{model_id}"],
            "configs_dir": str(engine_dir),
        },
    }, models_dir)
    mgr.scan()
    card = mgr.models["model-a"]
    assert card.artifact == art

    argv, cwd, env = _launch_bridge(mgr, card, "ninfer", "model-a", 9300)
    assert argv == ["ninfer-serve.exe", art, "--port", "9300", "--model-id", "model-a"]
    assert env is None   # no env_scrub → the child inherits the parent env


# ---------------------------------------------------------------------------
# _launch_bridge: per-card backend (exe) override
# ---------------------------------------------------------------------------

def _ninfer_backend_manager(tmp_path):
    """ModelManager with a NInfer-style engine whose argv[0] is a literal exe, plus a
    ``backends_dir`` holding two folders each containing ``ninfer-serve.exe``.

    Mirrors ``test_launch_bridge_artifact_token`` (derive_config off, {artifact} token)
    so the override tests exercise the real launch path; only argv[0] is under test.
    Returns ``(mgr, artifact_path)``.
    """
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "ninfer"; engine_dir.mkdir()
    art = str(engine_dir / "model-a.ninfer")
    _write_engine_config(engine_dir, "model-a", {"artifact": art})
    mgr = _manager_with_engines({
        "ninfer": {
            "enabled": True, "label": "NInfer", "config_key": "artifact",
            "derive_config": False,
            "argv": ["ninfer-serve.exe", "{artifact}", "--port", "{port}"],
            "configs_dir": str(engine_dir),
        },
    }, models_dir)
    mgr.scan()
    # Isolate backend discovery from the repo's real ./backends directory.
    backends = tmp_path / "backends"
    for name in ("b-dir-a", "b-dir-b"):
        d = backends / name
        d.mkdir(parents=True)
        (d / "ninfer-serve.exe").write_bytes(b"")
    mgr.backends_dir = backends
    return mgr, art


def test_launch_bridge_backend_override_rewrites_argv0(tmp_path):
    """cfg.backend rewrites argv[0] to the per-card exe; the exe NAME is inherited from
    the global template's argv[0] basename (single source of truth). argv[1:] unchanged."""
    mgr, art = _ninfer_backend_manager(tmp_path)
    card = mgr.models["model-a"]
    card.backend = "b-dir-a"

    argv, cwd, env = _launch_bridge(mgr, card, "ninfer", "model-a", 9400)
    expected_exe = str(mgr.backends_dir / "b-dir-a" / "ninfer-serve.exe")
    assert argv == [expected_exe, art, "--port", "9400"]


def test_launch_bridge_backend_override_empty_is_global(tmp_path):
    """No backend override (the default) → argv[0] stays the global template exe, exactly
    as before this feature (backward compatibility for existing NInfer cards)."""
    mgr, art = _ninfer_backend_manager(tmp_path)
    card = mgr.models["model-a"]
    card.backend = ""

    argv, cwd, env = _launch_bridge(mgr, card, "ninfer", "model-a", 9401)
    assert argv == ["ninfer-serve.exe", art, "--port", "9401"]


def test_launch_bridge_backend_override_missing_dir_raises(tmp_path):
    """A backend dir that does not contain the engine exe fails loudly rather than
    silently launching the global exe (a silent fallback would run the wrong binary)."""
    mgr, art = _ninfer_backend_manager(tmp_path)
    card = mgr.models["model-a"]
    card.backend = "no-such-backend"

    with pytest.raises(ValueError) as exc:
        _launch_bridge(mgr, card, "ninfer", "model-a", 9402)
    msg = str(exc.value)
    assert "no-such-backend" in msg
    assert "ninfer-serve.exe" in msg


def test_launch_bridge_backend_override_falls_back_to_no_exe_suffix(tmp_path):
    """A folder holding the bare exe (``ninfer-serve``, no ``.exe``) is also accepted,
    matching resolve_binary's Windows/unix exe-name fallback."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "ninfer"; engine_dir.mkdir()
    art = str(engine_dir / "model-a.ninfer")
    _write_engine_config(engine_dir, "model-a", {"artifact": art})
    mgr = _manager_with_engines({
        "ninfer": {
            "enabled": True, "label": "NInfer", "config_key": "artifact",
            "derive_config": False,
            "argv": ["ninfer-serve.exe", "{artifact}", "--port", "{port}"],
            "configs_dir": str(engine_dir),
        },
    }, models_dir)
    mgr.scan()
    backends = tmp_path / "backends"
    d = backends / "linux-dir"; d.mkdir(parents=True)
    (d / "ninfer-serve").write_bytes(b"")   # bare exe, no .exe
    mgr.backends_dir = backends
    card = mgr.models["model-a"]
    card.backend = "linux-dir"

    argv, cwd, env = _launch_bridge(mgr, card, "ninfer", "model-a", 9403)
    assert argv[0] == str(mgr.backends_dir / "linux-dir" / "ninfer-serve")


# ---------------------------------------------------------------------------
# _launch_bridge: per-engine global default backend (header engine selector)
# ---------------------------------------------------------------------------

def test_engine_selected_backend_separates_llama_and_bridge(tmp_path):
    """llama.cpp keeps selected_backend; bridge engines read their own map. Unknown
    engines/empty names fall back to the llama.cpp value (the pre-existing default)."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    mgr = _manager_with_engines({
        "ninfer": {"enabled": True, "label": "NInfer",
                   "argv": ["ninfer-serve.exe", "{artifact}"]},
    }, models_dir)
    mgr.selected_backend = "llama-global"
    mgr.engine_selected_backends["ninfer"] = "ninfer-global"

    assert mgr.engine_selected_backend("ninfer") == "ninfer-global"
    assert mgr.engine_selected_backend("llama") == "llama-global"
    assert mgr.engine_selected_backend(None) == "llama-global"
    assert mgr.engine_selected_backend("") == "llama-global"
    assert mgr.engine_selected_backend("unknown") == ""


def test_manager_reads_engine_selected_backends_from_launcher_config(tmp_path):
    """The map is config-backed (launcher.engine_selected_backends), so a restart keeps
    each engine's global default."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    cfg = _make_cfg({
        "models": {"root_dir": str(models_dir), "save_state_dir": str(models_dir / "states")},
        "launcher": {"engine_selected_backends": {"ninfer": "b-dir-a"}},
    })
    mgr = ModelManager(cfg)
    assert mgr.engine_selected_backend("ninfer") == "b-dir-a"


def test_launch_bridge_uses_engine_global_backend_when_card_has_none(tmp_path):
    """With no card `backend`, the launch uses the engine's header-selected default."""
    mgr, art = _ninfer_backend_manager(tmp_path)
    mgr.engine_selected_backends["ninfer"] = "b-dir-b"
    card = mgr.models["model-a"]
    card.backend = ""

    argv, cwd, env = _launch_bridge(mgr, card, "ninfer", "model-a", 9410)
    assert argv == [str(mgr.backends_dir / "b-dir-b" / "ninfer-serve.exe"),
                    art, "--port", "9410"]


def test_launch_bridge_card_backend_beats_engine_global_backend(tmp_path):
    """A card's own backend still overrides the engine-wide default."""
    mgr, art = _ninfer_backend_manager(tmp_path)
    mgr.engine_selected_backends["ninfer"] = "b-dir-b"
    card = mgr.models["model-a"]
    card.backend = "b-dir-a"

    argv, cwd, env = _launch_bridge(mgr, card, "ninfer", "model-a", 9411)
    assert argv[0] == str(mgr.backends_dir / "b-dir-a" / "ninfer-serve.exe")


def test_launch_bridge_stale_engine_global_backend_keeps_template_exe(tmp_path, caplog):
    """A stale *global* default warns and keeps argv[0] (only a card override hard-fails)."""
    mgr, art = _ninfer_backend_manager(tmp_path)
    mgr.engine_selected_backends["ninfer"] = "no-such-backend"
    card = mgr.models["model-a"]
    card.backend = ""

    with caplog.at_level(logging.WARNING, logger="autoloader"):
        argv, cwd, env = _launch_bridge(mgr, card, "ninfer", "model-a", 9412)
    assert argv == ["ninfer-serve.exe", art, "--port", "9412"]
    assert "no-such-backend" in caplog.text


def test_list_backends_is_parameterized_by_exe_names(tmp_path):
    """list_backends filters by exe name so the llama.cpp (default) and NInfer listings
    are independent: each engine sees only the folders it can actually run."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    mgr = _manager_with_engines({}, models_dir)
    backends = tmp_path / "backends"
    d1 = backends / "llama-dir"; d1.mkdir(parents=True)
    (d1 / "llama-server.exe").write_bytes(b"")
    d2 = backends / "ninfer-dir"; d2.mkdir(parents=True)
    (d2 / "ninfer-serve.exe").write_bytes(b"")
    (backends / "empty-dir").mkdir(parents=True)        # no exe → never listed
    mgr.backends_dir = backends

    llama = [b["id"] for b in mgr.list_backends()]        # default exe_names
    assert llama == ["llama-dir"]

    ninfer = [b["id"] for b in mgr.list_backends(["ninfer-serve.exe", "ninfer-serve"])]
    assert ninfer == ["ninfer-dir"]


def test_engine_backends_are_derived_per_engine(tmp_path):
    """_engine_backends() lists, per engine, the folders matching that engine's argv[0]
    basename. The status payload publishes this as launcher.engine_backends, so a card's
    per-card selector shows only the backends its own engine can run."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    mgr = _manager_with_engines({
        "ninfer": {"enabled": True, "label": "NInfer", "config_key": "artifact",
                   "derive_config": False,
                   "argv": ["N:/fake/ninfer-win-A/ninfer-serve.exe", "{artifact}", "--port", "{port}"]},
        "strata": {"enabled": True, "label": "Strata", "config_key": "exe",
                   "derive_config": False,
                   "argv": ["{interpreter}", "serve.py", "--port", "{port}"]},
    }, models_dir)
    backends = tmp_path / "backends"
    d = backends / "ninfer-win-A"; d.mkdir(parents=True); (d / "ninfer-serve.exe").write_bytes(b"")
    d = backends / "llama-A"; d.mkdir(parents=True); (d / "llama-server.exe").write_bytes(b"")
    mgr.backends_dir = backends

    eb = mgr._engine_backends()
    assert [b["id"] for b in eb["ninfer"]] == ["ninfer-win-A"]     # only ninfer-serve.exe dirs
    assert eb["strata"] == []                                      # token argv[0] → no folders


def test_ready_timeout_for_bridge_card(tmp_path):
    """D4: one helper, both copies agree — engine value for bridge, 120s for llama."""
    from tcp_forwarder import _JIT_LOAD_TIMEOUT
    models_dir = tmp_path / "models"; models_dir.mkdir()
    (models_dir / "model-a.gguf").write_bytes(b"GGUF_HEADER")
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    _write_engine_config(engine_dir, "card", {"exe": "s.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()

    assert mgr.ready_timeout_for("card") == 600.0          # the engine's value
    assert mgr.ready_timeout_for("model-a.gguf") == 120.0    # llama/unknown default
    # the forwarder's own non-bridge constant is untouched by this refactor
    assert _JIT_LOAD_TIMEOUT == 300.0
    # an id that does not exist must not explode (the JIT path probes before loading)
    assert mgr.ready_timeout_for("no-such-model") == 120.0


async def test_update_config_can_change_engine_config_path(tmp_path, monkeypatch):
    """E27: the config path is editable through the API (the UI now sends it).

    Before this refactor ModelConfigUpdate had no engine_config field at all, so the
    WebUI could not repoint a card — the input existed but was never wired.
    """
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    _write_engine_config(engine_dir, "card", {"exe": "s.exe"})
    moved = _write_engine_config(engine_dir, "card-moved", {"exe": "s2.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    _use_manager(monkeypatch, mgr)

    # valid new path applies, in memory and on disk. The overlay stays keyed by the
    # config the card was registered from (update_config reads the live entry's
    # engine_config); repointing records the new engine_config inside that file.
    await server.update_model_config("card", server.ModelConfigUpdate(engine_config=str(moved)))
    assert mgr.models["card"].engine_config == str(moved)
    saved = json.loads((cards_dir / "card.json").read_text(encoding="utf-8"))
    assert saved["engine_config"] == str(moved)

    # invalid new path is rejected with 400 and changes nothing
    with pytest.raises(HTTPException) as ei:
        await server.update_model_config("card", server.ModelConfigUpdate(
            engine_config=str(engine_dir / "does-not-exist.json")))
    assert ei.value.status_code == 400
    assert mgr.models["card"].engine_config == str(moved)

    # a card may not re-engine itself: no "engine" field exists to set
    assert "engine" not in server.ModelConfigUpdate.model_fields


async def test_update_config_can_repoint_to_artifact(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    art = _write_artifact(artifacts, "new-model.ninfer")
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan()
    _use_manager(monkeypatch, mgr)
    res = await server.add_engine_card_ep(
        server.EngineCardCreate(engine="ninfer", artifact=str(
            _write_artifact(artifacts, "old-model.ninfer")), name="Picker Card"))

    saved = await server.update_model_config(
        res["id"], server.ModelConfigUpdate(artifact=str(art)))
    sidecar = art.with_suffix(".json")
    assert saved["engine_config"] == str(sidecar)
    assert saved["artifact"] == str(art)
    assert sidecar.is_file()
    sidecar_data = json.loads(sidecar.read_text(encoding="utf-8"))
    assert sidecar_data["model_name"] == "Picker Card"


async def test_update_config_artifact_foreign_sidecar_409(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    art = _write_artifact(artifacts, "collide.ninfer")
    other = _write_artifact(artifacts, "other.ninfer")
    foreign = artifacts / "collide.json"
    foreign.write_text(json.dumps({"artifact": str(other.resolve())}), encoding="utf-8")
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan()
    _use_manager(monkeypatch, mgr)
    res = await server.add_engine_card_ep(
        server.EngineCardCreate(engine="ninfer", artifact=str(
            _write_artifact(artifacts, "old-model.ninfer")), name="Keep Card"))
    before = foreign.read_bytes()

    with pytest.raises(HTTPException) as ei:
        await server.update_model_config(
            res["id"], server.ModelConfigUpdate(artifact=str(art)))
    assert ei.value.status_code == 409
    assert foreign.read_bytes() == before


async def test_legacy_card_file_with_strata_config_key_loads(tmp_path):
    """§5: a pre-registry card (strata_config, no engine) still registers as strata."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    _write_engine_config(engine_dir, "strata-coder-iq1_m",
                         {"exe": "strata.exe", "model_name": "Coder IQ1_M"})
    # exactly the shape the old code wrote
    (cards_dir / "strata-coder-iq1_m.json").write_text(json.dumps({
        "name": "Coder IQ1_M",
        "strata_config": str(engine_dir / "strata-coder-iq1_m.json"),
        "pinned": True,
    }), encoding="utf-8")
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()

    # id is derived from the card's name (spaces→dashes); config/card files stay at the stem.
    mid = "Coder-IQ1_M"
    assert mid in mgr.models
    card = mgr.models[mid]
    assert card.engine == "strata"
    assert card.engine_config == str(engine_dir / "strata-coder-iq1_m.json")
    assert card.pinned is True
    assert card.is_bridge

    # re-saving rewrites it in the new shape (legacy key gone, engine recorded),
    # keyed by the CONFIG STEM — the same file the scan read it from.
    card.pinned = False
    await mgr.update_config(mid, ModelConfig(**{k: getattr(card, k) for k in (
        "name", "description", "tags", "default", "pinned", "auto_save_state",
        "min_free_vram_mib", "extra_args", "engine", "engine_config")}))
    data = json.loads((cards_dir / "strata-coder-iq1_m.json").read_text(encoding="utf-8"))
    assert data["engine"] == "strata"
    assert data["engine_config"] == str(engine_dir / "strata-coder-iq1_m.json")
    assert "strata_config" not in data


async def test_add_engine_card_generic_endpoint_and_alias(tmp_path, monkeypatch):
    """D6: POST /v1/models/engine is generic; the strata path is a working alias."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    elsewhere = tmp_path / "elsewhere"; elsewhere.mkdir()
    src = _write_engine_config(elsewhere, "newcard", {"exe": "s.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    _use_manager(monkeypatch, mgr)

    res = await server.add_engine_card_ep(
        server.EngineCardCreate(engine="strata", engine_config=str(src)))
    assert res == {"id": "newcard"}
    assert (cards_dir / "newcard.json").exists()

    # deprecated alias reaches the same generic implementation
    other = _write_engine_config(elsewhere, "aliascard", {"exe": "s.exe"})
    res2 = await server.add_strata_card_ep(server.StrataCardCreate(strata_config=str(other)))
    assert res2 == {"id": "aliascard"}

    # unknown engine → clean 400
    with pytest.raises(HTTPException) as ei_unknown:
        await server.add_engine_card_ep(
            server.EngineCardCreate(engine="nope", engine_config=str(src)))
    assert ei_unknown.value.status_code == 400
    assert "nope" in str(ei_unknown.value.detail)


async def test_list_engines_reports_errors(tmp_path, monkeypatch):
    """GET /v1/engines feeds the WebUI dropdown and explains unusable engines."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    _use_manager(monkeypatch, mgr)

    out = await server.list_engines()
    assert [e["name"] for e in out] == ["strata"]
    entry = out[0]
    assert entry["label"] == "Strata"
    assert entry["enabled"] is True
    assert entry["ready"] is True
    assert entry["error"] == ""
    assert entry["cards_dir"] == str(cards_dir)

    # a broken engine is reported, not hidden
    mgr.engines["strata"]["interpreter"] = str(engine_dir / "gone" / "python.exe")
    mgr._validate_engines()
    broken = (await server.list_engines())[0]
    assert broken["ready"] is False
    assert "interpreter" in broken["error"]

    # and a disabled one is flagged too
    mgr.engines["strata"].pop("_errors", None)
    mgr.engines["strata"]["interpreter"] = str(engine_dir / ".venv" / "python.exe")
    mgr.engines["strata"]["serve_script"] = str(engine_dir / "serve" / "server.py")
    mgr.engines["strata"]["enabled"] = False
    off = (await server.list_engines())[0]
    assert off["ready"] is False
    assert "disabled" in off["error"]


# ---------------------------------------------------------------------------
# Bridge-card model id: derived from model_name (spaces→dashes); display name keeps spaces.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_bridge_card_model_id_from_name_and_stem(tmp_path):
    """A card's callable id is its model_name with spaces→dashes; with no model_name the
    id is the config-file stem (backward-compat). The display name (GET /v1/models "name")
    keeps its spaces, and the on-disk overlay stays keyed by the config stem — independent
    of the id."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    # Card WITH a spaced model_name → id is the dashed name, NOT the config stem.
    _write_engine_config(engine_dir, "foo-card", {"exe": "s.exe", "model_name": "Foo Bar Baz"})
    # Card WITHOUT a model_name → id is the config stem.
    _write_engine_config(engine_dir, "stem-only", {"exe": "s.exe"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()

    assert "Foo-Bar-Baz" in mgr.models          # id = model_name with dashes
    assert "stem-only" in mgr.models            # id = file stem when name unset
    assert "foo-card" not in mgr.models         # the config stem is NOT the id
    assert mgr.models["Foo-Bar-Baz"].name == "Foo Bar Baz"   # display keeps spaces

    payload = {p["id"]: p for p in await mgr.list_models()}
    assert "Foo-Bar-Baz" in payload and "stem-only" in payload
    assert payload["Foo-Bar-Baz"]["id"] == "Foo-Bar-Baz"
    assert payload["Foo-Bar-Baz"]["name"] == "Foo Bar Baz"


@pytest.mark.asyncio
async def test_discovered_card_edit_survives_rescan(tmp_path):
    """Guard the overlay read/write key alignment: editing a DISCOVERED card whose id
    differs from its config stem must persist to the CONFIG-STEM card file and survive a
    rescan. Breaks if the write keys by the registry id while the read keys by the stem
    (or vice versa) — the edit would silently vanish."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    # model_name makes the id ("Keep-Me") differ from the config stem ("keepme").
    src = _write_engine_config(engine_dir, "keepme", {"exe": "s.exe", "model_name": "Keep Me"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    mid = "Keep-Me"
    assert mid in mgr.models

    # Edit through the update path (extra_args), exactly as the WebUI does.
    cfg = mgr.models[mid]
    cfg.extra_args = ["--edited", "yes"]
    await mgr.update_config(mid, cfg)

    # The overlay must be written at the CONFIG STEM, never at the id.
    assert (cards_dir / "keepme.json").exists()
    assert not (cards_dir / "Keep-Me.json").exists()

    # A rescan re-reads the overlay from the same config-stem key → the edit survives.
    mgr.scan()
    assert mid in mgr.models
    assert mgr.models[mid].extra_args == ["--edited", "yes"]


# ---------------------------------------------------------------------------
# Hardening: name edits are rejected on config-backed cards; id collisions are observable.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rename_config_backed_card_rekeys_and_persists(tmp_path, monkeypatch):
    """PUT config with a new name on a config-backed card → 200: the registry re-keys to the
    new dashed id (old id gone), the new display name is served, and the SOURCE config file's
    model_name is updated (other keys intact). A subsequent scan() keeps the new id (no revert)."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    src = _write_engine_config(engine_dir, "keepme",
                              {"exe": "s.exe", "model_name": "Keep Me", "artifact": "keep.gguf"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    assert "Keep-Me" in mgr.models
    _use_manager(monkeypatch, mgr)

    saved = await server.update_model_config("Keep-Me", server.ModelConfigUpdate(name="Renamed Card"))
    assert saved["name"] == "Renamed Card"
    assert "Keep-Me" not in mgr.models
    assert "Renamed-Card" in mgr.models
    assert mgr.models["Renamed-Card"].name == "Renamed Card"

    # SOURCE config file updated, every other key intact
    data = json.loads(src.read_text(encoding="utf-8"))
    assert data["model_name"] == "Renamed Card"
    assert data["artifact"] == "keep.gguf"
    assert data["exe"] == "s.exe"

    # a rescan keeps the new id (no revert to the old name)
    mgr.scan()
    assert "Renamed-Card" in mgr.models and "Keep-Me" not in mgr.models


@pytest.mark.asyncio
async def test_rename_conflict_returns_400(tmp_path, monkeypatch):
    """Renaming to a name already used by another model returns 400 and leaves the registry
    and the source config file UNCHANGED."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    src_a = _write_engine_config(engine_dir, "a", {"exe": "s.exe", "model_name": "A One"})
    _write_engine_config(engine_dir, "b", {"exe": "s.exe", "model_name": "B Two"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    assert "A-One" in mgr.models and "B-Two" in mgr.models
    _use_manager(monkeypatch, mgr)

    with pytest.raises(HTTPException) as ei:
        await server.update_model_config("A-One", server.ModelConfigUpdate(name="B Two"))
    assert ei.value.status_code == 400
    # registry unchanged
    assert "A-One" in mgr.models and "B-Two" in mgr.models
    assert mgr.models["A-One"].name == "A One"
    # source config unchanged
    assert json.loads(src_a.read_text(encoding="utf-8"))["model_name"] == "A One"


@pytest.mark.asyncio
async def test_rename_while_loaded_returns_400(tmp_path, monkeypatch):
    """Renaming a card that is currently loaded returns 400 (unload first); the model stays
    under the old id and nothing is persisted."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    src = _write_engine_config(engine_dir, "keepme", {"exe": "s.exe", "model_name": "Keep Me"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    mgr.scan()
    mid = "Keep-Me"
    assert mid in mgr.models
    mgr.loaded[mid] = object()   # simulate a running process (no subprocess in these tests)
    _use_manager(monkeypatch, mgr)

    with pytest.raises(HTTPException) as ei:
        await server.update_model_config(mid, server.ModelConfigUpdate(name="Renamed"))
    assert ei.value.status_code == 400
    assert "unload" in ei.value.detail.lower()
    # model stays under the old id, config unchanged
    assert mid in mgr.models and "Renamed" not in mgr.models
    assert mgr.models[mid].name == "Keep Me"
    assert json.loads(src.read_text(encoding="utf-8"))["model_name"] == "Keep Me"


@pytest.mark.asyncio
async def test_scan_skips_id_collision_with_warning(tmp_path, caplog):
    """Two configs whose model_name derives to the SAME id: the first registers, the second
    is skipped and a warning naming the config path and the colliding id is logged. The
    first id wins and only one entry exists under it."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    # Two distinct config files, identical model_name → identical derived id "Dup-Id".
    _write_engine_config(engine_dir, "aaa", {"exe": "s.exe", "model_name": "Dup Id"})
    _write_engine_config(engine_dir, "bbb", {"exe": "s.exe", "model_name": "Dup Id"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    with caplog.at_level(logging.WARNING):
        mgr.scan()

    mid = "Dup-Id"
    assert mid in mgr.models
    assert mgr.models[mid].engine_config == str(engine_dir / "aaa.json")   # first (sorted) wins
    assert any("collides" in r.message and "Dup-Id" in r.message for r in caplog.records)
    assert sum(1 for m in mgr.models if m == mid) == 1   # second absent


@pytest.mark.asyncio
async def test_scan_warns_on_ambiguous_display_name_but_keeps_both(tmp_path, caplog):
    """Two configs whose model_names are case-insensitively equal but derive to DISTINCT ids
    (case is preserved in ids): the ambiguity warning fires, and BOTH cards still register
    (the name collision is made observable, not a reason to drop a card)."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    engine_dir = tmp_path / "strata"; engine_dir.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    # Distinct ids ("Dup-Name" vs "DUP-NAME") but the same case-insensitive display name.
    _write_engine_config(engine_dir, "aaa", {"exe": "s.exe", "model_name": "Dup Name"})
    _write_engine_config(engine_dir, "bbb", {"exe": "s.exe", "model_name": "DUP NAME"})
    mgr = _bridge_manager(tmp_path, models_dir, engine_dir, cards_dir)
    with caplog.at_level(logging.WARNING):
        mgr.scan()

    assert "Dup-Name" in mgr.models and "DUP-NAME" in mgr.models   # both kept
    assert any("ambiguous" in r.message for r in caplog.records)   # observable
    assert not any("collides" in r.message for r in caplog.records)  # no id collision here


# ---------------------------------------------------------------------------
# Artifact picker: scan + content-based sidecar detection + auto-sidecar create
# ---------------------------------------------------------------------------

def _ninfer_manager(tmp_path, models_dir, artifacts_dir, cards_dir) -> ModelManager:
    """ModelManager with an ``engines.ninfer`` native-exe entry + the picker keys.

    Mirrors the real ninfer engine (``config_key: artifact``, native argv referencing
    ``{artifact}``/``{port}``/``{model_id}``) so boot validation does NOT require an
    interpreter and the engine is 'ready' for the add endpoint. No configs_dir: only the
    global artifacts_base_dir/artifact_ext picker path is exercised. Nothing is launched.
    """
    cfg = _make_cfg({
        "models": {"root_dir": str(models_dir), "save_state_dir": str(models_dir / "states")},
        "artifacts_base_dir": str(artifacts_dir),
        "engines": {
            "ninfer": {
                "enabled": True,
                "label": "NInfer",
                "argv": ["{artifact}", "--port", "{port}", "--model-id", "{model_id}"],
                "config_key": "artifact",
                "derive_config": False,
                "artifact_ext": ".ninfer",
                "cards_dir": str(cards_dir),
                "ready_timeout_seconds": 600,
            },
        },
    })
    mgr = ModelManager(cfg)
    mgr.temp_dir = models_dir.parent / "temp"
    mgr.temp_dir.mkdir(parents=True, exist_ok=True)
    return mgr


def _write_artifact(artifacts_dir: Path, rel: str, body: bytes = b"NINFER") -> Path:
    """Create a fake ``.ninfer`` artifact (or junk) under ``artifacts_dir``, making dirs."""
    p = artifacts_dir / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)
    return p


async def test_engine_artifacts_listing_and_exclusions(tmp_path, monkeypatch):
    """GET /v1/engines/{name}/artifacts lists *.{ext} recursively, excluding junk.

    Excluded: ``*.json`` (sidecars / shared settings), hidden files, ``__pycache__``,
    and wrong-extension files.
    """
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    a = _write_artifact(artifacts, "a.ninfer")
    b = _write_artifact(artifacts, "sub/b.ninfer")
    _write_artifact(artifacts, "a.ninfer.json")            # a sidecar
    _write_artifact(artifacts, "ignoreme.txt")             # wrong extension
    _write_artifact(artifacts, "model.shared-settings.json")
    _write_artifact(artifacts, ".hidden.ninfer")           # hidden
    _write_artifact(artifacts, "__pycache__/c.ninfer")     # bytecode cache subtree
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)

    arts = await server.list_engine_artifacts("ninfer")
    paths = {x["path"] for x in arts}
    assert str(a) in paths and str(b) in paths
    for junk in ("a.ninfer.json", "ignoreme.txt", "model.shared-settings.json",
                 ".hidden.ninfer", "__pycache__/c.ninfer"):
        assert str(artifacts / junk) not in paths
    entry = next(x for x in arts if x["path"] == str(a))
    assert entry["has_sidecar"] is False and entry["sidecar_path"] == ""
    assert entry["size"] > 0


async def test_artifacts_sidecar_detection_is_content_based(tmp_path, monkeypatch):
    """Regression (Major #1): has_sidecar is decided by the sidecar's config_key VALUE.

    An arbitrarily-named sidecar pointing at the artifact is detected; a file NAMED
    like the artifact's derived sidecar but referencing a DIFFERENT artifact is NOT.
    """
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    art = _write_artifact(artifacts, "model.ninfer")
    other = _write_artifact(artifacts, "other.ninfer")
    # arbitrarily named sidecar whose artifact field points at `art`
    sidecar = artifacts / "totally-unrelated-name.json"
    sidecar.write_text(json.dumps({"artifact": str(art.resolve()), "model_name": "X"}),
                       encoding="utf-8")
    # decoy: filename matches the derived sidecar of `art` but references `other`
    (artifacts / "model.json").write_text(json.dumps({"artifact": str(other.resolve())}),
                                          encoding="utf-8")
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)

    arts = {x["path"]: x for x in await server.list_engine_artifacts("ninfer")}
    assert arts[str(art)]["has_sidecar"] is True
    assert arts[str(art)]["sidecar_path"] == str(sidecar)   # NOT model.json


def test_write_engine_config_creates_absolute_sidecar(tmp_path):
    """Auto-sidecar write: <artifact-stem>.json next to the artifact, absolute + model_name."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    art = _write_artifact(artifacts, "sub/newmodel.ninfer")
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)

    sidecar = mgr.write_engine_config(art, "New Model", "ninfer")
    assert sidecar == artifacts / "sub" / "newmodel.json"
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    assert data["artifact"] == str(art.resolve())   # absolute (ninfer has no cwd)
    assert data["model_name"] == "New Model"


def test_write_engine_config_never_clobbers_existing_sidecar(tmp_path):
    """A content-matched sidecar (arbitrarily named, extra keys) is reused byte-identically."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    art = _write_artifact(artifacts, "keepme.ninfer")
    existing = artifacts / "odd.json"
    existing.write_text(json.dumps(
        {"artifact": str(art.resolve()), "model_name": "Original", "custom": "preserve me"}),
        encoding="utf-8")
    before = existing.read_text(encoding="utf-8")
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)

    out = mgr.write_engine_config(art, "Different Name", "ninfer")
    assert out == existing
    assert existing.read_text(encoding="utf-8") == before   # byte-identical, custom key kept
    assert json.loads(existing.read_text(encoding="utf-8"))["custom"] == "preserve me"


async def test_add_engine_card_from_artifact_writes_sidecar_and_registers(tmp_path, monkeypatch):
    """End-to-end: artifact-only submit writes the sidecar, keys the card off it, registers."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    art = _write_artifact(artifacts, "mymodel.ninfer")
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)

    res = await server.add_engine_card_ep(
        server.EngineCardCreate(engine="ninfer", artifact=str(art), name="My Model"))
    assert res == {"id": "My-Model"}
    sidecar = artifacts / "mymodel.json"
    assert sidecar.is_file()
    sdata = json.loads(sidecar.read_text(encoding="utf-8"))
    assert sdata["artifact"] == str(art.resolve()) and sdata["model_name"] == "My Model"
    card = json.loads((cards_dir / "mymodel.json").read_text(encoding="utf-8"))  # keyed by sidecar stem
    assert card["engine_config"] == str(sidecar)
    assert card["engine"] == "ninfer" and card["name"] == "My Model"
    assert mgr.models["My-Model"].engine == "ninfer"


async def test_add_engine_card_persists_overlay_fields(tmp_path, monkeypatch):
    """Regression (Major #3): tags/extra_args/min_free_vram_mib/description/pinned persist."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    art = _write_artifact(artifacts, "ovl.ninfer")
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)

    await server.add_engine_card_ep(server.EngineCardCreate(
        engine="ninfer", artifact=str(art), name="OVL Model",
        tags=["chat", "vision"], extra_args=["--flash-attn", "--no-torch"],
        min_free_vram_mib=1234, description="d", pinned=True, default=True))
    card = json.loads((cards_dir / "ovl.json").read_text(encoding="utf-8"))
    assert card["tags"] == ["chat", "vision"]
    assert card["extra_args"] == ["--flash-attn", "--no-torch"]
    assert card["min_free_vram_mib"] == 1234
    assert card["description"] == "d" and card["pinned"] is True
    assert card["default"] is True
    cfg = mgr.models["OVL-Model"]
    assert cfg.tags == ["chat", "vision"] and cfg.min_free_vram_mib == 1234


async def test_add_engine_card_same_stem_different_artifact_409(tmp_path, monkeypatch):
    """Regression (Major #2): two same-basename artifacts in different subdirs -> 409."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    a1 = _write_artifact(artifacts, "dir1/x.ninfer")
    a2 = _write_artifact(artifacts, "dir2/x.ninfer")
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)

    r1 = await server.add_engine_card_ep(
        server.EngineCardCreate(engine="ninfer", artifact=str(a1), name="One"))
    assert r1 == {"id": "One"}
    # a2 resolves to sidecar dir2/x.json; its stem (x) collides with dir1/x.json's card,
    # and that card's engine_config points at a DIFFERENT artifact.
    with pytest.raises(HTTPException) as ei:
        await server.add_engine_card_ep(
            server.EngineCardCreate(engine="ninfer", artifact=str(a2), name="Two"))
    assert ei.value.status_code == 409
    assert "different" in str(ei.value.detail)
    assert "Two" not in mgr.models and "One" in mgr.models


async def test_add_engine_card_engine_config_flow_still_works(tmp_path, monkeypatch):
    """Backward compat: a pre-existing sidecar path (no artifact) still registers."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    src = tmp_path / "extra" / "legacy.json"
    src.parent.mkdir()
    src.write_text(json.dumps({"artifact": "some.model", "model_name": "Legacy"}), encoding="utf-8")
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)

    res = await server.add_engine_card_ep(
        server.EngineCardCreate(engine="ninfer", engine_config=str(src)))
    assert res == {"id": "Legacy"}
    assert json.loads(
        (cards_dir / "legacy.json").read_text(encoding="utf-8"))["engine_config"] == str(src)


async def test_add_engine_card_artifact_only_validates_exactly_one(tmp_path, monkeypatch):
    """Regression (Major #4): engine_config is Optional so artifact-only is NOT a schema 422.

    Handler logic enforces exactly-one (400); a wrong field TYPE is a schema rejection
    (the path FastAPI turns into a 422) -- the distinction being pinned here.
    """
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    art = _write_artifact(artifacts, "ok.ninfer")
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)

    # Artifact-only constructs fine (no schema error -> no FastAPI 422) and succeeds.
    res = await server.add_engine_card_ep(server.EngineCardCreate(engine="ninfer", artifact=str(art)))
    assert res == {"id": "ok"}

    with pytest.raises(HTTPException) as ei_none:   # neither source -> handler 400
        await server.add_engine_card_ep(server.EngineCardCreate(engine="ninfer"))
    assert ei_none.value.status_code == 400 and "exactly one" in str(ei_none.value.detail)

    with pytest.raises(HTTPException) as ei_both:   # both sources -> handler 400
        await server.add_engine_card_ep(
            server.EngineCardCreate(engine="ninfer", artifact=str(art), engine_config=str(art)))
    assert ei_both.value.status_code == 400

    with pytest.raises(HTTPException) as ei_missing:   # missing artifact file -> handler 400
        await server.add_engine_card_ep(
            server.EngineCardCreate(engine="ninfer", artifact=str(artifacts / "nope.ninfer")))
    assert ei_missing.value.status_code == 400 and "not found" in str(ei_missing.value.detail)

    with pytest.raises(HTTPException) as ei_eng:      # unknown engine -> handler 400
        await server.add_engine_card_ep(
            server.EngineCardCreate(engine="ghost", artifact=str(art)))
    assert ei_eng.value.status_code == 400

    # Schema-level rejection (FastAPI 422 class): a non-int VRAM field, not a handler 400.
    with pytest.raises(ValidationError):
        server.EngineCardCreate(engine="ninfer", artifact=str(art), min_free_vram_mib="abc")


async def test_engine_artifacts_empty_when_unconfigured_and_unknown_engine_400(tmp_path, monkeypatch):
    """Empty list when the global base or artifact_ext is unset; 400 on unknown engine."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)
    mgr.artifacts_base_dir = None              # global base unset
    mgr.engines["ninfer"].pop("artifact_ext")  # per-engine filter unset
    assert await server.list_engine_artifacts("ninfer") == []

    with pytest.raises(HTTPException) as ei:
        await server.list_engine_artifacts("nope")
    assert ei.value.status_code == 400


async def test_list_engines_reports_has_artifacts(tmp_path, monkeypatch):
    """GET /v1/engines exposes has_artifacts so the UI chooses picker vs manual fallback."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)
    assert (await server.list_engines())[0]["has_artifacts"] is True
    mgr.engines["ninfer"].pop("artifact_ext")
    assert (await server.list_engines())[0]["has_artifacts"] is False


async def test_add_engine_card_foreign_sidecar_at_stem_409(tmp_path, monkeypatch):
    """Regression: a foreign <stem>.json (config_key -> a DIFFERENT artifact) is NOT
    overwritten — picker add returns 409 and the foreign file stays byte-identical."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    art = _write_artifact(artifacts, "collide.ninfer")
    other = _write_artifact(artifacts, "other.ninfer")
    # A sidecar sitting exactly at the derived stem (art.with_suffix('.json')) but its
    # config_key VALUE points at `other`, not `art`.
    foreign = artifacts / "collide.json"
    foreign.write_text(json.dumps(
        {"artifact": str(other.resolve()), "model_name": "Other", "keep": 1},
        indent=2, ensure_ascii=False), encoding="utf-8")
    before = foreign.read_bytes()
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)

    with pytest.raises(HTTPException) as ei:
        await server.add_engine_card_ep(
            server.EngineCardCreate(engine="ninfer", artifact=str(art), name="Collide"))
    assert ei.value.status_code == 409
    assert "different artifact" in str(ei.value.detail)
    assert foreign.read_bytes() == before            # never clobbered
    assert "Collide" not in mgr.models               # no card created


async def test_set_artifacts_base_dir_persists_and_reloads(tmp_path, monkeypatch):
    """POST /v1/settings/artifacts_base_dir writes config.yaml + reloads the runtime base."""
    cfg_path = tmp_path / "config.yaml"
    monkeypatch.setattr(server, "CONFIG_PATH", str(cfg_path))
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    target = tmp_path / "newbase"; target.mkdir()
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)
    assert mgr.artifacts_base_dir == Path(artifacts).resolve()

    res = await server.set_artifacts_base_dir(server.ArtifactsBaseDirSet(path=str(target)))
    assert Path(res["artifacts_base_dir"]) == target.resolve()
    assert mgr.artifacts_base_dir == target.resolve()           # runtime reload
    written = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert Path(written["artifacts_base_dir"]).resolve() == target.resolve()


async def test_set_artifacts_base_dir_rejects_missing_dir(tmp_path, monkeypatch):
    """A non-existent path → 400; runtime base unchanged, nothing written."""
    monkeypatch.setattr(server, "CONFIG_PATH", str(tmp_path / "config.yaml"))
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)
    before = mgr.artifacts_base_dir
    with pytest.raises(HTTPException) as ei:
        await server.set_artifacts_base_dir(
            server.ArtifactsBaseDirSet(path=str(tmp_path / "no_such_dir")))
    assert ei.value.status_code == 400
    assert mgr.artifacts_base_dir == before


async def test_engine_artifacts_scan_recurses_under_global_base(tmp_path, monkeypatch):
    """Global base is scanned recursively: a .ninfer under an engine-named subdir
    (the real Beta/NInfer layout) is found via the shared base + per-engine ext."""
    models_dir = tmp_path / "models"; models_dir.mkdir()
    base = tmp_path / "base"; (base / "NInfer").mkdir(parents=True)
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    _write_artifact(base, "NInfer/zz.ninfer")
    mgr = _ninfer_manager(tmp_path, models_dir, base, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)
    arts = await server.list_engine_artifacts("ninfer")
    assert any(Path(x["path"]).name == "zz.ninfer" for x in arts)


async def test_set_artifacts_base_dir_rejects_relative_path(tmp_path, monkeypatch):
    """A relative path → 400 (the base must be absolute)."""
    monkeypatch.setattr(server, "CONFIG_PATH", str(tmp_path / "config.yaml"))
    models_dir = tmp_path / "models"; models_dir.mkdir()
    artifacts = tmp_path / "artifacts"; artifacts.mkdir()
    cards_dir = tmp_path / "cards"; cards_dir.mkdir()
    mgr = _ninfer_manager(tmp_path, models_dir, artifacts, cards_dir)
    mgr.scan(); _use_manager(monkeypatch, mgr)
    before = mgr.artifacts_base_dir
    with pytest.raises(HTTPException) as ei:
        await server.set_artifacts_base_dir(
            server.ArtifactsBaseDirSet(path="relative/sub"))
    assert ei.value.status_code == 400
    assert mgr.artifacts_base_dir == before