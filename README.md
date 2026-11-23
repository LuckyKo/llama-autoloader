# llama-autoloader

A **JIT (Just-In-Time) model loader** and **OpenAI-compatible proxy** for [llama.cpp](https://github.com/ggerganov/llama.cpp). Drop your `.gguf` files into a directory and llama-autoloader will discover them, spawn `llama-server` processes on demand, manage GPU memory, and expose a unified OpenAI-style API — all from a single endpoint.

## Features

- **JIT Model Loading** — Models are loaded on first API request and auto-unloaded after idle timeout
- **OpenAI-Compatible API** — Drop-in replacement for `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`
- **Multi-Backend Support** — Dynamically switch between different `llama-server` builds with per-model overrides
- **Vision Module Auto-Pairing** — Automatically detects and pairs `mmproj` vision projector files with their models
- **Session State Persistence** — Auto-save and restore KV cache state across model switches
- **LRU Auto-Eviction** — Automatically unloads least-recently-used models to stay within GPU memory limits
- **Live WebUI Dashboard** — Real-time GPU/RAM monitoring, model management, and one-click controls
- **Automatic Model-Type Classification** — Cards are grouped and badged by type (text, vision, audio, speech-to-text, embeddings, draft, codec, vision projector), auto-detected from GGUF metadata with a per-model override
- **Per-Model Configuration** — Sidecar `.gguf.json` files for custom launch args, context size, GPU layers, etc.

---

## Quick Start

### Prerequisites

- Python 3.10+
- One or more [llama.cpp](https://github.com/ggerganov/llama.cpp) builds (place in `./backends/`)
- NVIDIA GPU with `nvidia-smi` (optional, for GPU monitoring)

### Installation

```bash
pip install -r requirements.txt
```

### Configuration

Edit `config.yaml`:

```yaml
launcher:
  host: 127.0.0.1
  port: 9124
  base_port: 9001          # first port assigned to spawned llama-servers
  engine_selected_backends: {}   # per-engine default backend dirs (bridge engines)

llama_server:
  binary: llama-server     # fallback binary name/path
  default_args: "--no-webui --parallel 1 --jinja"
  backends_dir: ./backends
  selected_backend: ""     # global backend folder name (empty = auto-detect)

models:
  root_dir: "/path/to/your/models"   # directory to scan recursively for *.gguf
  idle_timeout_seconds: 300
  max_loaded_models: 1               # LRU eviction threshold (hard count cap)
  auto_save_state: false             # auto save/restore session state on switch
  occupancy_profiles: true           # auto-measure per-model VRAM/RAM in the sidecar
  vram:                              # memory-aware admission (needs occupancy_profiles)
    enabled: true
    headroom_mb: 1024                # per-GPU MB kept free for desktop/other apps
    marginal_shortfall_mb: 64        # MB shortfall tolerated once eviction is exhausted (0 = strict)
    ram_headroom_mb: 4096            # system commit-limit guard
    unknown: evict_all               # evict_all | refuse | allow (new model, no profile)
    reclaim_wait_s: 1.5              # pause after eviction before re-sampling
  save_state_dir: ./states

gpu:
  poll_interval_seconds: 2
```

### Running

```bash
python server.py
# or
python server.py --host 127.0.0.1 --port 9124
```

Open **http://127.0.0.1:9124** in your browser for the WebUI dashboard.

The header's **Engine** pulldown scopes the **Backend** pulldown to that engine's backend
folders. Picking a backend stores it as that engine's global default; a card's own
`backend` field still overrides it. Script-based engines (e.g. strata/basalt) have no
binary folders, so only the default is offered.


---

## Running Multiple Instances

The autoloader binds **three** things, and each instance needs its own set:

| What | Port | Controlled by |
|------|------|---------------|
| WebUI + OpenAI API (raw TCP forwarder) | 9124 | `--port` |
| Internal FastAPI / uvicorn | 1235 | `--internal-port` |
| First port for spawned engines | 9001+ | `--base-port` |

```bash
# Instance 1
python server.py --port 1234 --internal-port 1235 --base-port 9001

# Instance 2, fully independent
python server.py --port 9126 --internal-port 1245 --base-port 9101
```

**Only `--port` is required.** The other two fall back to `$AUTOLOADER_INTERNAL_PORT`,
then `1235`, and `launcher.base_port` from `config.yaml`.

- **Internal port** — if the default is already taken, the instance **auto-advances** to
  the next free port and logs a warning telling you which one it took (pin it with
  `--internal-port` for reproducible restarts). If you pass `--internal-port`
  explicitly and it is busy, startup fails immediately with a readable message rather
  than silently moving it.
- **Engine base port** — per-model ports self-heal by scanning upward past anything
  already listening, so a shared `base_port` still works, just less predictably. Pass
  `--base-port` to keep each instance's engines in a predictable range.
- **Main port** — if it is busy, startup fails fast with a readable message.

Every startup prints a banner listing the resolved ports, so you can always see what an
instance actually bound:

```
llama-autoloader instance
  WebUI + OpenAI API : http://127.0.0.1:9126   (raw TCP forwarder)
  Internal FastAPI    : 1236   (forwarder falls back here)
  Engine port range   : 9001+   (one port per model)
```

> **Shared on-disk state is *not* instance-scoped.** `models.save_state_dir`
> (`states/`), `engine_cards/` and `temp/` are shared by every instance. In particular
> `temp/<engine>/<model>.json` derived configs are written on load and **deleted on
> unload**, so if two instances have the same bridge card loaded, the first one to unload
> removes the config the other is still using. Give concurrent instances separate
> `save_state_dir` / `temp` directories if that matters to you.

---

## Environment Variables

Tunables that have no `config.yaml` key are read from the process environment. All values are optional and fall back to the defaults shown; they are read at startup.

| Variable | Default | Effect |
|----------|---------|--------|
| `AUTOLOADER_INTERNAL_PORT` | 1235 | Internal FastAPI / uvicorn port (see Running Multiple Instances) |
| `AUTOLOADER_JIT_LOAD_TIMEOUT` | 300 | Seconds to wait for a JIT load before giving up |
| `AUTOLOADER_MAX_RECOVERY_WAITERS` | 32 | Cap on forwarder threads waiting on one engine's recovery; beyond the cap a retryable 503 is returned |
| `AUTOLOADER_LIVENESS_SILENCE` | 10 | Seconds of backend silence before a liveness check is triggered on an in-flight request |
| `AUTOLOADER_LIVENESS_FAILURES` | 2 | Consecutive failed `/health` probes before an engine is declared dead |
| `AUTOLOADER_LIVENESS_PROBE_INTERVAL` | 10 | Minimum seconds between `/health` probes per engine (prevents a health-check stampede) |
| `AUTOLOADER_RECOVERY_BACKOFF_BASE` | 5 | Base seconds for exponential recovery backoff (doubled per consecutive failure) |
| `AUTOLOADER_RECOVERY_BACKOFF_MAX` | 300 | Cap on recovery backoff in seconds |

---

## Directory Structure

```
llama-autoloader/
├── server.py            # Main server application
├── config.yaml          # Configuration file
├── requirements.txt     # Python dependencies
├── start.bat            # Windows quick-start script
├── backends/            # llama-server builds (auto-scanned)
│   ├── llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.21.0/
│   │   └── llama-server.exe
│   └── llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.23.1/
│       └── llama-server.exe
├── states/              # Saved KV cache session states
├── static/
│   └── index.html       # WebUI dashboard
└── /path/to/models/     # Your .gguf model files (configured in config.yaml)
    ├── MyModel-Q4_K_M.gguf
    ├── MyModel-Q4_K_M.gguf.json    # Optional sidecar config
    └── mmproj-MyModel-F16.gguf     # Vision projector (auto-paired)
```

---

## Per-Model Sidecar Config

Each model can have an optional sidecar JSON file (`<model>.gguf.json`) placed next to the `.gguf` file:

```json
{
  "name": "My Model 7B",
  "description": "A fine-tuned chat model",
  "args": "--temp 0.7 --top-k 40",
  "ctx_size": 8192,
  "n_gpu_layers": 999,
  "default": false,
  "pinned": false,
  "auto_save_state": false,
  "backend": "",
  "use_mmproj": true,
  "mmproj_file": "mmproj-MyModel-F16.gguf",
  "estimated_vram_mb": 5000,
  "occupancy_profiles": {
    "a1b2c3d4e5f6:0a1b2c3d4e5f": {
      "vram_mb": 14200,
      "gpus_mb": {"GPU-1234...": 14200},
      "ram_mb": 22100,
      "ram_delta_mb": 22100,
      "ram_rss_mb": 21400,
      "ram_private_mb": 21400,
      "source": "stream"
    }
  },
  "tags": ["chat", "7B"],
  "type_override": ""
}
```

| Field              | Type     | Default | Description                                                                 |
|--------------------|----------|---------|-----------------------------------------------------------------------------|
| `name`             | string   | `""`    | Human-readable display name                                                 |
| `description`      | string   | `""`    | Model description                                                           |
| `args`             | string   | `""`    | Extra CLI arguments appended to `llama-server`                              |
| `ctx_size`         | int      | `8192`  | Context window size (`--ctx-size`)                                          |
| `n_gpu_layers`     | int      | `999`   | GPU layers to offload (`--n-gpu-layers`)                                    |
| `default`          | bool     | `false` | Informational default marker; LLM proxy requests must still name a model |
| `pinned`           | bool     | `false` | Never auto-unload this model (exempt from LRU eviction)                     |
| `auto_save_state`  | bool     | `false` | Auto save/restore KV cache state on model unload/load                       |
| `backend`          | string   | `""`    | Force a specific backend build for this model (folder name in `backends/`)   |
| `use_mmproj`       | bool     | `true`  | Enable vision projector if an `mmproj` file is detected                     |
| `mmproj_file`      | string   | `""`    | Explicit vision projector filename (auto-detected if empty)                 |
| `estimated_vram_mb`| int      | `0`     | Estimated VRAM usage hint (for display only)                                |
| `occupancy_profiles`| object  | `{}`    | Auto-measured VRAM/RAM occupancy, keyed by hardware + launch fingerprint (written by the profiler, not user-editable) |
| `tags`             | string[] | `[]`    | Tags for filtering in the WebUI                                             |
| `type_override`    | string   | `""`    | Pin the card to a model type; empty = auto-detect (see below)                |

`occupancy_profiles` is filled in automatically, once per hardware + launch
configuration (GPU set/driver, engine/backend, normalized argv, model file size/mtime),
while the model is the only resident engine. The sample is taken on the model's first
streaming request after a load, then frozen: later requests do not resample it, and a
model that already has a profile for its current key is not measured again until the key
changes (edited args, new backend/driver, replaced model file). It records a coarse
before/after VRAM delta per GPU plus `max(system RAM delta, process RSS)` —
approximations, not calibrated measurements. Commit charge is stored for diagnostics but
excluded from `ram_mb`, since a GPU-backed engine can commit tens of GB that are never
resident in RAM. Disable with `models.occupancy_profiles: false`.

The WebUI card shows VRAM **per card** (`GPU0 ≈… · GPU1 ≈…`), because placement is
per card (`--devices`/tensor split/autofit) and admission is decided per card; hover for
card names, the total, system Δ / resident RSS / commit, source and measurement time. A
loaded engine shows its measured profile; an offline card shows the newest stored profile
for the current hardware.

### Memory-aware admission

When both `models.occupancy_profiles` and `models.vram.enabled` are on, load admission
uses the measured profiles. `max_loaded_models` remains a hard **count** cap; the memory
check decides *when* LRU eviction runs, not *which* model is evicted:

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `true` | Use measured memory for admission (inert while profiling is off) |
| `headroom_mb` | `1024` | Free VRAM kept per GPU for the desktop and other apps |
| `marginal_shortfall_mb` | `64` | Per-card/RAM shortfall tolerated once eviction is exhausted (`0` = strict) |
| `ram_headroom_mb` | `4096` | Free system RAM/commit kept as a safety margin |
| `unknown` | `evict_all` | Policy when the incoming model has no profile for this hardware + launch config |
| `reclaim_wait_s` | `1.5` | Pause after an eviction before re-sampling free memory |

Both headroom values are editable at runtime from the WebUI **Global Settings** modal
(`VRAM Headroom per GPU` / `RAM Headroom`, in MiB); saving applies them immediately and
persists them to `config.yaml`.

For a pending load the manager compares the stored footprint (per GPU, plus RAM) against
what is free right now, minus headroom and minus reservations for loads that are still
starting. If it fits, every resident stays loaded and the model co-loads. If not, the
LRU model is evicted one at a time until it fits; if no evictable model can make room, a
shortfall within `marginal_shortfall_mb` is still admitted (the profile is a coarse
system delta and the desktop's own VRAM moves), otherwise the load is refused rather than
soft-capping memory. The tolerance is only applied while `max_loaded_models` still has a
free slot, so it can never raise the resident count; the engine's own fit check remains
the final authority. Pinned, busy, and mid-load models are never victims.

A model with no profile for this hardware + launch configuration is new. With the default
`unknown: evict_all`, every evictable resident is unloaded first so the new model runs
solo and can be measured cleanly; `refuse` refuses the load, and `allow` falls back to
count-only behaviour. A profile captured while another model was resident is discarded,
so a co-loaded engine's next solo load refreshes the measurement.

---

## Model Type Classification

Every card gets exactly one **model type**. It drives the WebUI grouping, the filter
chips, the card badge, and an advisory hint on component files.

| Type                | Meaning                                              | Servable alone? |
|---------------------|------------------------------------------------------|-----------------|
| `text`              | Chat / completion model (the default)                | yes |
| `vision`            | Multimodal — vision built into the weights (`qwen3vl`, `llava`, …) | yes |
| `audio`             | Text-to-speech / audio output (`kokoro`, `audiocpp`)  | yes |
| `asr`               | Speech-to-text (`whisper`)                           | yes |
| `embedding`         | Encoder-only; serves `/v1/embeddings`                | embeddings only |
| `draft`             | Speculative-decoding draft / MTP                     | no — component |
| `codec`             | Audio codec / VAE / tokenizer                        | no — component |
| `mmproj`            | Vision projector (`--mmproj`)                        | no — component |

### How the type is detected

Resolution order (first match wins):

1. **`type_override`** — the sidecar field / Edit-modal selector. Always wins.
2. **Vision projector** — `general.type == "mmproj"` in the GGUF header, else a
   `mmproj` marker in the filename.
3. **Auxiliary component** — filename markers (`vae`, `wavtokenizer`, `codec`,
   `vocoder`, `tokenizer-`; `mtp-`, `draft-`, `speculative`). Checked *before* the
   architecture table because some codecs ship under the same architecture as their
   host model (`yue2-vae` and `yue2-3b` are both `audiocpp`).
4. **`general.architecture`** — mapped through a table of architectures whose family
   implies a modality.
5. **Filename family** — for generic architectures (`outetts`, `kokoro`, `whisper`, …).
6. **`text`** — a plain decoder.

Steps 2–5 read only the GGUF header; no tensor data is touched.

> Auto-detection is a good default, not a guarantee. Some weights report a misleading
> architecture — `OuteTTS` reports `olmo` and carries no audio tensors, so only its
> filename gives it away; `Laya` reports `modern-bert` despite being a multimodal model.
> Use **Edit → Model type** to pin those, or **Auto-detect** to release the pin.

The `text`-generation type is orthogonal to the `vision` **tag**: a text LLM with a
paired `mmproj` stays in the Text Generation group and keeps its `vision` tag.

`arch` and `model_type` are derived and recomputed on every scan, so they are never
written into the sidecar — only `type_override` is persisted.

> **Vision projectors are not listed as their own cards.** `scan()` filters `mmproj`
> files out of the registry and pairs them onto host models, exactly as before. They are
> classified so the pairing and the host's `vision` tag stay correct, but they do not
> appear in the model grid.

---

## Engine Badges (Bridge Cards)

Cards backed by a configured engine (`engines:` in `config.yaml` — Strata today) carry a
second badge next to the type badge:

```
[ Text Generation ]  [ ⚙ Strata ]  chat  pinned
```

- **Dashed** border, so it reads as structural rather than as one of your own tags.
- **Coloured per engine**, derived from the engine name, so Strata looks identical on
  every card and across reloads.
- Tooltip shows the engine's state. A **red `!`** plus an inline warning appears when the
  engine failed boot-time validation, e.g.
  `⚠ Strata engine is misconfigured: engines.strata.interpreter is not set` — the same
  reason a load would return as a 400, surfaced before you try.
- Llama cards (the default engine) get no engine badge.
- If a card references an engine missing from the registry, the badge falls back to the
  raw engine name and warns that loading will fail with a 400.

Engine metadata comes from `GET /v1/engines` and is fetched once at startup (plus after
adding or deleting a card) — it is static config, so it is deliberately *not* part of the
per-tick refresh.

---

## API Reference

Base URL: `http://127.0.0.1:9124`

All endpoints return JSON unless otherwise noted. Models are automatically loaded (JIT) on first inference request if not already loaded.

> The raw-TCP forwarder also accepts `/api/v1` as an alias for `/v1`, so `/api/v1/chat/completions`, `/api/v1/models`, etc. route identically to their `/v1/...` forms.

---

### OpenAI-Compatible Endpoints

These endpoints are fully compatible with the OpenAI API format. Point any OpenAI-compatible client at `http://127.0.0.1:9124` and it will work.

#### `POST /v1/chat/completions`

Chat completion (streaming and non-streaming). Auto-loads the requested model if needed.

```bash
curl http://127.0.0.1:9124/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "MyModel-Q4_K_M.gguf",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

> **Note:** LLM proxy requests must include a `model` field. The raw-TCP forwarder rejects
> requests it cannot route instead of guessing (which previously risked sending a request
> to an unrelated model). Management/status endpoints do not need it.

#### `POST /v1/completions`

Text completion (OpenAI legacy format).

```bash
curl http://127.0.0.1:9124/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "MyModel-Q4_K_M.gguf",
    "prompt": "Once upon a time",
    "max_tokens": 100
  }'
```

#### `POST /v1/embeddings`

Generate embeddings for input text.

```bash
curl http://127.0.0.1:9124/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "MyModel-Q4_K_M.gguf",
    "input": "The quick brown fox"
  }'
```

---

### Model Management

#### `GET /v1/models`

List all discovered models with their current status.

```bash
curl http://127.0.0.1:9124/v1/models
```

**Response:**
```json
{
  "object": "list",
  "data": [
    {
      "id": "MyModel-Q4_K_M.gguf",
      "object": "model",
      "created": 1753182000,
      "owned_by": "llama-autoloader",
      "loaded": true,
      "ready": true,
      "port": 9001,
      "tags": ["chat", "7B"],
      "size_mb": 4200.5,
      "default": false,
      "model_type": "text",
      "model_type_override": "",
      "model_type_label": "Text Generation",
      "arch": "llama",
      "auxiliary": false
    }
  ]
}
```

| Field | Type | Description |
|-------|------|-------------|
| `model_type` | string | Effective type driving the WebUI group + badge |
| `model_type_override` | string | The user's pin; `""` means auto-detected |
| `model_type_label` | string | Display name for `model_type` |
| `arch` | string | Raw `general.architecture` (`""` if absent) |
| `auxiliary` | bool | True for component types (codec / draft / mmproj) |

#### `GET /v1/models/{model_id}`

Get detailed info and full config for a specific model.

```bash
curl http://127.0.0.1:9124/v1/models/MyModel-Q4_K_M.gguf
```

**Response:**
```json
{
  "id": "MyModel-Q4_K_M.gguf",
  "object": "model",
  "config": {
    "name": "My Model 7B",
    "ctx_size": 8192,
    "n_gpu_layers": 999,
    "backend": "",
    "use_mmproj": true,
    "mmproj_file": "mmproj-MyModel-F16.gguf",
    "..."
  },
  "loaded": true
}
```

#### `PUT /v1/models/{model_id}/config`

Update a model's sidecar config. Only include the fields you want to change.

```bash
curl -X PUT http://127.0.0.1:9124/v1/models/MyModel-Q4_K_M.gguf/config \
  -H 'Content-Type: application/json' \
  -d '{
    "ctx_size": 16384,
    "n_gpu_layers": 40,
    "tags": ["chat", "large-ctx"],
    "pinned": true
  }'
```

**Updatable fields:** `name`, `description`, `args`, `ctx_size`, `n_gpu_layers`, `default`, `pinned`, `auto_save_state`, `backend`, `use_mmproj`, `mmproj_file`, `estimated_vram_mb`, `tags`, `model_type`

`model_type` accepts any type from the table above. Send `""` to clear the pin and
return the card to auto-detection. An unknown value is rejected with **400**.

#### `GET /v1/models/{model_id}/port`

Get the raw TCP port of a loaded model's `llama-server` (bypass the autoloader data path). Returns 503 when known but not loaded.

```bash
curl http://127.0.0.1:9124/v1/models/MyModel-Q4_K_M.gguf/port
```

---

### Model Loading / Unloading

#### `POST /v1/models/{model_id}/load`

Explicitly load (pre-warm) a model without sending an inference request.

```bash
curl -X POST http://127.0.0.1:9124/v1/models/MyModel-Q4_K_M.gguf/load
```

**Response:**
```json
{
  "id": "MyModel-Q4_K_M.gguf",
  "port": 9001,
  "pid": 12345,
  "ready": true
}
```

#### `POST /v1/models/{model_id}/unload`

Unload a model and terminate its `llama-server` process. Returns **500** if the
process could not be verifiably terminated; the model then stays listed as loaded
so the unload can be retried.

```bash
curl -X POST http://127.0.0.1:9124/v1/models/MyModel-Q4_K_M.gguf/unload
```

#### `POST /v1/models/{model_id}/interrupt`

Cancel in-flight generation without unloading the model. Soft by default; add `?hard=true` to kill+unload.

```bash
curl -X POST http://127.0.0.1:9124/v1/models/MyModel-Q4_K_M.gguf/interrupt
curl -X POST 'http://127.0.0.1:9124/v1/models/MyModel-Q4_K_M.gguf/interrupt?hard=true'
```

#### `DELETE /v1/models/{model_id}`

Delete an engine bridge card (user-added). Unloads it first if loaded. Llama/GGUF models cannot be deleted via this endpoint.

```bash
curl -X DELETE http://127.0.0.1:9124/v1/models/strata-coder-iq3_xxs
```

#### `POST /v1/unload_all`

Unload all currently loaded models. The response reports per-model outcomes:

```json
{
  "unloaded_all": true,
  "unloaded": ["model-a.gguf"],
  "failed": []
}
```

If any engine process survives termination the endpoint returns **500** with
`unloaded_all: false` and a `failed` entry per model (`model`, `pid`, `reason`).
Those models stay tracked as loaded, so callers can retry and `/v1/models`
remains truthful.

```bash
curl -X POST http://127.0.0.1:9124/v1/unload_all
```

#### `POST /v1/scan`

Re-scan the models directory for new/removed `.gguf` files.

```bash
curl -X POST http://127.0.0.1:9124/v1/scan
```

---

### Vision Module Toggle

#### `POST /v1/models/{model_id}/vision/toggle`

Toggle the vision projector (`--mmproj`) on or off for a model.

> **Pairing rules.** A projector is auto-paired to a model in its directory when it is
> the only eligible model there. If several eligible models share the directory, the
> projector is only attached on a clear, unique name match — and a projector is **never**
> auto-attached to an `mmproj`, `codec` or `draft` model, which have no vision tower. Set
> `mmproj_file` explicitly to override any of this.

```bash
curl -X POST http://127.0.0.1:9124/v1/models/MyModel-Q4_K_M.gguf/vision/toggle
```

**Response:**
```json
{
  "id": "MyModel-Q4_K_M.gguf",
  "use_mmproj": false,
  "mmproj_file": "mmproj-MyModel-F16.gguf"
}
```

> **Note:** The model must be reloaded for this change to take effect on a running instance.

---

### Session State Management

Save and restore KV cache state (slot 0) for fast context resumption.

#### `POST /v1/models/{model_id}/state/save`

```bash
curl -X POST http://127.0.0.1:9124/v1/models/MyModel-Q4_K_M.gguf/state/save \
  -H 'Content-Type: application/json' \
  -d '{"label": "my-session"}'
```

NInfer engines can additionally pin the save to the caller's own retained session. The
Chat Completions response reports a `session_digest` beside the final SSE chunk; pass it
back so the save cannot capture another agent's session in the shared slot:

```bash
curl -X POST http://127.0.0.1:9124/v1/models/MyModel-Q4_K_M.gguf/state/save \
  -H 'Content-Type: application/json' \
  -d '{"label": "my-session", "session_digest": "3dedad9d832949e2"}'
```

Saves must happen while the model is loaded and the engine still retains that session
(its retention window is bounded by the card's `--checkpoint-sessions`); a 400 means the
model was evicted, and a 409 lists the sessions the engine does retain instead.

#### `POST /v1/models/{model_id}/state/load`

```bash
curl -X POST http://127.0.0.1:9124/v1/models/MyModel-Q4_K_M.gguf/state/load \
  -H 'Content-Type: application/json' \
  -d '{"label": "my-session"}'
```

#### `GET /v1/models/{model_id}/state`

List all saved state labels for a model.

```bash
curl http://127.0.0.1:9124/v1/models/MyModel-Q4_K_M.gguf/state
```

**Response:**
```json
{
  "id": "MyModel-Q4_K_M.gguf",
  "labels": ["default", "my-session"]
}
```

#### `DELETE /v1/models/{model_id}/state/{label}`

Delete a saved state label for a model.

```bash
curl -X DELETE http://127.0.0.1:9124/v1/models/MyModel-Q4_K_M.gguf/state/my-session
```

---

### Backend Management

#### `GET /v1/backends`

List all available `llama-server` builds detected in the `backends/` directory.

```bash
curl http://127.0.0.1:9124/v1/backends
```

**Response:**
```json
{
  "backends": [
    {
      "id": "llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.21.0",
      "name": "llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.21.0",
      "path": "N:\\...\\backends\\llama.cpp-...-2.21.0\\llama-server.exe"
    },
    {
      "id": "llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.23.1",
      "name": "llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.23.1",
      "path": "N:\\...\\backends\\llama.cpp-...-2.23.1\\llama-server.exe"
    }
  ],
  "selected_backend": "",
  "default_binary": "llama-server",
  "resolved_global_binary": "N:\\...\\backends\\llama.cpp-...-2.21.0\\llama-server.exe"
}
```

#### `POST /v1/backend/select`

Set the global default backend for an engine. With no `engine` (or `"engine": "llama"`) it targets llama.cpp; all llama models without a per-model override use that build. For a bridge engine it stores `launcher.engine_selected_backends[<engine>]`, and cards of that engine without their own `backend` use it at launch.

```bash
# llama.cpp
curl -X POST http://127.0.0.1:9124/v1/backend/select \
  -H 'Content-Type: application/json' \
  -d '{"backend": "llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.23.1"}'

# a bridge engine (e.g. NInfer)
curl -X POST http://127.0.0.1:9124/v1/backend/select \
  -H 'Content-Type: application/json' \
  -d '{"engine": "ninfer", "backend": "ninfer-win-x86_64-nvidia-cuda13.4-120a"}'
```

Pass `{"backend": ""}` (plus `engine` for a bridge engine) to reset that engine to its default.

**Backend Resolution Order:**
1. Per-model `backend` field (from sidecar config)
2. Global default for that engine (`selected_backend` for llama.cpp, `engine_selected_backends[<engine>]` for bridge engines)
3. llama.cpp only: first available build scanned from `backends/`, then the fallback `binary` value from `config.yaml`; bridge engines keep their configured `argv[0]`

---

### Bridge Engines (Engine Cards)

#### `GET /v1/engines`

List configured bridge engines with readiness status.

```bash
curl http://127.0.0.1:9124/v1/engines
```

### Vision Projectors

#### `GET /v1/mmproj`

List every vision projector under the models root, and which model owns it.

Projectors are deliberately **not** model cards, so this is the only place they appear
at all. It exists because a pairing is otherwise a one-way invisible fact: a card shows
"vision" without saying which file provides it, and a projector attached to nothing is
not shown anywhere — so an orphan was undetectable from the UI.

```json
{
  "count": 2,
  "unpaired": 1,
  "projectors": [
    { "name": "mmproj-F16.gguf", "path": "...", "dir": "...", "size_mb": 1143.0,
      "owner": "Qwen3.8-27B-UD-Q4_K_XL.gguf", "source": "explicit", "enabled": true },
    { "name": "mmproj-F32.gguf", "path": "...", "dir": "...", "size_mb": 1584.4,
      "owner": "", "source": "", "enabled": false }
  ]
}
```

`owner` is the model id, or `""` when unpaired. `source` is `explicit` (set in a
sidecar) or `auto` (inferred at scan). `enabled` is whether the owner will actually pass
`--mmproj`.

#### Vision provenance on `GET /v1/models`

Each model additionally carries:

| Field | Meaning |
| --- | --- |
| `mmproj_file` | The **configured** name. Empty when the link was inferred. |
| `mmproj_resolved` | The file that actually reaches `--mmproj`. |
| `mmproj_source` | `explicit` (you set it) or `auto` (we inferred it). |
| `has_mmproj` | Whether a projector resolves at all. |

The WebUI shows these as a `vision ← <filename>` tag on the card (with `auto` and `off`
markers) plus a collapsible **Vision projectors** panel listing every projector and its
owner. `mmproj_resolved` is separate from `mmproj_file` precisely because an inferred
pairing has to be distinguishable from a deliberate one — otherwise a wrong pairing is
indistinguishable from a right one.

#### `GET /v1/engines/{name}/artifacts`

List artifacts for the engine's WebUI picker — recursive under `engines.<name>.artifacts_dir`,
filtered by `artifact_ext`; `*.json`, hidden files and `__pycache__` are excluded. Reports
`path`/`size`/`has_sidecar`/`sidecar_path`, where the sidecar is detected by **content**,
not filename. An empty list means no picker is configured (the UI uses the manual path).

```bash
curl http://127.0.0.1:9124/v1/engines/ninfer/artifacts
```

#### `POST /v1/models/engine`

Register a bridge card for any configured engine. Supply **exactly one** of
`engine_config` (an existing sidecar) or `artifact` (the artifact — a sidecar is
auto-created next to it and the card is keyed off that resolved sidecar). Optional one-shot
fields: `name`, `description`, `tags`, `extra_args`, `min_free_vram_mib`, `pinned`,
`default` (`name` doubles as the sidecar's `model_name`).

```bash
# Manual (existing sidecar path)
curl -X POST http://127.0.0.1:9124/v1/models/engine \
  -H 'Content-Type: application/json' \
  -d '{"engine":"strata","engine_config":"N:/work/WD/Strata/coder-iq3_xxs.json"}'

# Artifact picker (auto-sidecar; no hand-edited JSON)
curl -X POST http://127.0.0.1:9124/v1/models/engine \
  -H 'Content-Type: application/json' \
  -d '{"engine":"ninfer","artifact":"N:/work/stuff/Beta/NInfer/mymodel.ninfer","name":"My Model","tags":["chat"]}'
```

> **Add a bridge card via the WebUI:** open the Engines view and click **Add card**. Pick
> an engine; if it has an artifacts picker (`artifacts_dir` + `artifact_ext` set in
> `config.yaml`), choose a `.ninfer` from the **Artifact** list — a sidecar is created next
> to it on save and the card registers immediately. Engines without a picker fall back to
> the manual **Engine config** path. Optional Tags / Extra args / Min free VRAM fields are
> written onto the card in one shot.

#### `POST /v1/models/strata`

**Deprecated** alias of `POST /v1/models/engine` with `engine="strata"`.

---

### System Status & Health

#### `GET /health` · `GET /v1/health`

Simple health check.

```bash
curl http://127.0.0.1:9124/health
```

**Response:**
```json
{
  "status": "ok",
  "models_loaded": 1
}
```

#### `GET /v1/status`

Full system status including GPU info, RAM, loaded models, backends, and per-model resource usage.

```bash
curl http://127.0.0.1:9124/v1/status
```

**Response:**
```json
{
  "launcher": {
    "host": "127.0.0.1",
    "port": 9124,
    "binary": "N:\\...\\llama-server.exe",
    "selected_backend": "",
    "backends": [...],
    "engine_backends": {"ninfer": [...], "strata": []},
    "engines": [{"name": "llama", "label": "llama.cpp"}, {"name": "ninfer", "label": "NInfer"}],
    "engine_selected_backends": {"llama": "", "ninfer": ""}
  },
  "gpus": [
    {
      "index": 0,
      "name": "NVIDIA GeForce RTX 4090",
      "total_mb": 24564,
      "used_mb": 5120,
      "free_mb": 19444,
      "utilization_pct": 12.0
    }
  ],
  "ram": {
    "total_mb": 32768,
    "used_mb": 12000,
    "free_mb": 20768,
    "pct": 36.6
  },
  "models_loaded": 1,
  "models_total": 26,
  "idle_timeout": 300,
  "max_loaded_models": 1,
  "hardware": {
    "fingerprint": "a1b2c3d4e5f6",
    "label": "NVIDIA GeForce RTX 4090 / driver 555.99"
  },
  "occupancy_profiles": true,
  "per_model": {
    "MyModel-Q4_K_M.gguf": {
      "ram_mb": 350,
      "vram_mb": 4800,
      "occupancy": {
        "vram_mb": 14200,
        "gpus_mb": {"GPU-1234...": 14200},
        "ram_mb": 21000,
        "source": "stream"
      }
    }
  },
  "uptime_models": [
    {
      "id": "MyModel-Q4_K_M.gguf",
      "port": 9001,
      "pid": 12345,
      "uptime_s": 142.5,
      "last_used_s_ago": 3.2,
      "ready": true
    }
  ],
  "recovery_failures": [
    {
      "model": "MyModel-Q4_K_M.gguf",
      "port": 9001,
      "generation": 3,
      "attempts": 2,
      "reason": "engine exited during load",
      "failed_at": 1234.5,
      "retry_after_s": 12.4
    }
  ]
}
```

`recovery_failures` is a list (sorted by model) with one entry per model currently under a recovery cooldown: `model`, `port`, `generation`, `attempts` (consecutive failed reloads), `reason` (last failure), `failed_at` (monotonic timestamp of the failure), and `retry_after_s` (seconds remaining before the next attempt). It is an empty list when no model is in a failed-recovery state. The forwarder also sends a `Retry-After` header on recovery/JIT 503 responses.

---

### Runtime Settings

#### `GET /v1/settings`

Get current runtime settings.

#### `PUT /v1/settings`

Partial update (idle timeout, max loaded models, auto-save state, poll interval, default args, base port, selected backend). Persists to `config.yaml`; `host`/`port` changes require restart.

```bash
curl -X PUT http://127.0.0.1:9124/v1/settings \
  -H 'Content-Type: application/json' \
  -d '{"max_loaded_models": 2, "idle_timeout_seconds": 1800}'
```

---

### Raw Pass-Through

#### `{METHOD} /v1/raw/{model_id}/{path}`

Forward any request directly to a loaded model's `llama-server` instance. Useful for accessing native llama.cpp endpoints like `/slots`, `/tokenize`, `/detokenize`.

> **Registered 2026-10-18** — this was documented before but never actually routed, so
> every call returned 404. It does **not** JIT-load; it returns 503 if the model is not
> already resident.
>
> Note for slot operations: llama-server takes `action` in the **query string** but
> `filename` in the **JSON body**. `?action=save&filename=x.bin` returns 400.

```bash
# Tokenize text
curl -X POST http://127.0.0.1:9124/v1/raw/MyModel-Q4_K_M.gguf/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"content": "Hello world"}'

# Get slot info
curl http://127.0.0.1:9124/v1/raw/MyModel-Q4_K_M.gguf/slots

# Save slot 0 (action in query, filename in body)
curl -X POST 'http://127.0.0.1:9124/v1/raw/MyModel-Q4_K_M.gguf/slots/0?action=save' \
  -H 'Content-Type: application/json' -d '{"filename": "state.bin"}'
```

---

### WebSocket Live Updates

#### `WS /ws`

Connect via WebSocket for real-time status updates (pushed every 1 second). The payload is identical to `GET /v1/status`.

```javascript
const ws = new WebSocket('ws://127.0.0.1:9124/ws');
ws.onmessage = (ev) => {
  const status = JSON.parse(ev.data);
  console.log('GPU usage:', status.gpus[0]?.used_mb, 'MB');
  console.log('Models loaded:', status.models_loaded);
};
```

---

## Integration Examples

### Python (OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:9124/v1",
    api_key="not-needed"
)

response = client.chat.completions.create(
    model="MyModel-Q4_K_M.gguf",
    messages=[{"role": "user", "content": "What is the meaning of life?"}],
    stream=True
)

for chunk in response:
    print(chunk.choices[0].delta.content or "", end="")
```

### SillyTavern / Text Generation WebUI

Set the API endpoint to:
```
http://127.0.0.1:9124
```
API type: **OpenAI-compatible**. No API key required.

### Continue.dev (VS Code)

```json
{
  "models": [{
    "title": "Local LLM",
    "provider": "openai",
    "model": "MyModel-Q4_K_M.gguf",
    "apiBase": "http://127.0.0.1:9124/v1",
    "apiKey": "not-needed"
  }]
}
```

---

## How It Works

1. **Scan** — On startup, recursively scans `models.root_dir` for `.gguf` files (excluding `mmproj` vision modules)
2. **JIT Load** — When an API request arrives for a model that isn't loaded, spawns a `llama-server` subprocess on an available port
3. **Proxy** — Forwards the request to the model's `llama-server` process and streams the response back
4. **Idle Reaper** — A background task checks every 10 seconds and unloads models that have been idle longer than `idle_timeout_seconds`
5. **LRU Eviction** — `max_loaded_models` is a hard count cap. Eviction picks the least-recently-used unpinned model (excluding pinned, busy, and mid-load models). With `models.vram` enabled, measured VRAM/RAM decides *when* to evict: a model that fits co-loads, otherwise evict the LRU until it fits. If no eligible model can be evicted, or the eviction fails, the load is refused with an error rather than proceeding over surviving processes.
6. **Dead-Backend Recovery** — If a resident engine dies silently, the next LLM request detects the refused connection, evicts/reloads that model once (shared by concurrent requests), and retries the request instead of returning a permanent 502

---

## License

MIT
