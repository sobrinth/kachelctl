# Cross-cutting concepts

## Configuration model and layering

Values are resolved from lowest to highest priority:

1. llama.cpp's built-in defaults, and `general.sampling.*` from the GGUF, which llama.cpp reads itself.
1. `[args]` in `harness.toml`: machine-wide args such as `threads`.
2. `[defaults.args]` in `models.toml`: applies to all models (router `[*]` section).
3. `[families.<arch>]`: per model family, e.g. recommended sampling for Qwen4. Model cards recommend per family, not
   per quant (Lemonade's pattern).
4. The `inherits` chain, then the model entry itself.
5. `--set key=value` on `serve`/`run`, for one start (`key=` removes an arg; `ctx-size` sets the context).
6. Policies on the result: `ctx-size` from `capabilities.context`; `n-cpu-moe` set → `fit=off` + all layers on the
   GPU, otherwise `fit=on` + `fit-target`. Because `--set` comes before the policies, `--set n-cpu-moe=` brings back
   `--fit`.
7. Raw extra args after `--`, appended to the command line unvalidated (llama.cpp: for most flags the last occurrence wins; list flags such
   as `override-tensor` accumulate).

Both files carry a top-level `version` (the config format); kachelctl checks it against the range it reads before
parsing the rest (ADR config dir). The full, commented example is `examples/models.toml`.

```toml
[defaults.args]
jinja = true
flash-attn = "auto"
parallel = 1
metrics = true

[families.qwen4exp.args]          # keyed by GGUF general.architecture
temp = 1.0
top-p = 0.95
top-k = 20
min-p = 0.0

[models.qwen4]
description = "Qwen4-35B-A3B, Unsloth UD-Q4_K_XL, thinking on"
source = { hf = "unsloth/Qwen4-35B-A3B-GGUF", include = ["UD-Q4_K_XL/*"] }
files = ["UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"]   # first = -m, others = --shard
build = "unsloth"
capabilities = { context = 131072, tools = true, reasoning = true, vision = false }   # -> ctx-size
args = { lazy-mode = "on", n-cpu-moe = 40, moe-cache-mib = 6144, reasoning = "on" }

[models.qwen4-agent]
inherits = "qwen4"
capabilities = { context = 262144 }
args = { parallel = 2, kv-unified = true, spec-type = "none", moe-cache-mib = 4608 }
```

## Flag validation

- Flags are a free-form `map<String, toml::Value>` rendered as `--key value`. `true` renders as `--key` and `false`
  as `--no-key`.
- The set of valid flags comes from `--help` of the **pinned** build (`--completion-bash` omits the `--no-*` forms). Unknown keys are an
  error in `check` and a warning on `serve`. Flags the target binary does not take (e.g. server-only flags for
  llama-cli) are dropped.
- Value errors (bad enum, out of range) are not caught statically; they show when the server starts (`serve
  --dry-run` prints the command, `bench` reports a variant that fails to load).
- Router INI keys must be known flags or preset-only keys (`load-on-startup`, `stop-timeout`). Unknown keys make
  llama-server abort, so harness-only data never goes into the INI.

## Capabilities and consistency

`capabilities` describes the model to clients and is checked against `args`:
- `tools = true` requires `jinja`.
- `context` must equal `ctx-size`: the context is pinned, see the fit ADR.
- `vision = true` requires an mmproj in `files` or `mmproj`.
- `reasoning = true` together with `reasoning = "off"` is a warning.

`effort_aliases` (inherited, merged) maps reasoning-effort names the chat template rejects to ones it accepts, e.g.
`medium = "low"`. Clients send OpenAI levels; an unknown level fails the request. On every start kachelctl reads the
template from the GGUF, prepends the mapping as Jinja and passes the result as `--chat-template-file`
(`~/.local/state/kachelctl/templates/<id>.jinja`): no template copy in the config that could go stale.

Later, an export to LiteLLM/aihub-core `model_info` (`max_input_tokens`, `supports_function_calling`, …) can be
generated from the same data.

## Reproducibility record (the lock)

See the [lock file ADR](../decisions/2026_12_14_lock_file_for_builds_and_models.md). The lock stores the commit,
cmake flags and toolchain per build, and the repo, revision, path, size and sha256 per file. It also stores a hash of
the effective chat template per model, so silent template changes in re-uploads become visible.

## Errors, logging, output

- `thiserror` error enums per crate. Errors carry context (which model, file or flag). No `unwrap`/`expect`/`panic`
  (clippy deny).
- `tracing` with env-filter (`RUST_LOG`). Logs go to stderr in plain format, which journald accepts as is.
- Every command supports `--json` for scripting. `doctor` findings have stable ids (e.g. `cuda.nvcc-missing`).
- Human output is styled on a terminal (colours, emoji markers; `style.rs`) and byte-for-byte plain when
  piped, with `--json`, with `NO_COLOR` or `--color never`. Only emoji with `Emoji_Presentation` (always two
  cells wide) are used, never `U+FE0F` variants like `⚠️`, whose width terminals and tmux disagree on. `serve`
  keeps tracing's timestamped format, which `logs` parses.

## Process supervision

- Children run in their own process group (tokio `process_group` + `nix::killpg`), so the whole tree is cleaned up.
- Signals are forwarded. Shutdown is graceful, with a timeout, then a kill.
- Readiness is `/health` with a long timeout. A hung-backend watchdog (no progress while slots are busy) is optional
  for later.
- In the background (`start`), systemd restarts a crashed server at most 3 times in 10 minutes.

## Admission and idle sleep

- Parallel slots share one KV pool. The admission coordinator in front of llama-server admits generation requests by
  exact token count, holds what does not fit yet, and answers what can never fit with the API's own overflow error
  ([ADR](../decisions/2026_12_17_kv_admission_coordinator.md)). It fails open: when unsure, it forwards unchanged.
- `sleep-idle-seconds` unloads the model when idle. Nothing kachelctl polls may count as activity: `status` reads
  `/props` and `/metrics`, never `/slots`, and the coordinator reads `/slots` only while requests wait.
- `kachelctl sleep` does the same on demand, in place: the router unloads through `POST /models/unload`, a
  single-model server through `POST /sleep`, which `sleep.patch` adds to the build (`[builds.X] patches`, hashed
  into the lock; [ADR](../decisions/2026_12_20_sleep_now_via_build_patch.md)). The request is one-shot: the
  wake-up clears it, so the idle timer resumes.

## Security

- Default bind is `127.0.0.1`. Non-local binding requires `api_key_file` (the coordinator checks the key itself before
  counting anything) or the explicit opt-in `allow_unauthenticated = true` (`serve` warns, `check` reports a
  warning; restrict the port with a firewall). With the coordinator on, llama-server binds loopback only, so its
  internal port cannot bypass admission or the key check.
- Secrets (HF token, API key) come from the environment or a file outside the repo, never from committed config.
- Downloaded GGUFs are data. Chat templates inside them are Jinja executed by llama.cpp's own engine. Uncensored
  (abliterated) community models are marked in the registry (`provenance = "community"`).

## Performance concepts (Qwen4-class MoE on 16 GB)

- Attention, shared experts and the KV cache go on the GPU. Routed experts of the first N layers go in RAM
  (`n-cpu-moe`, or chosen by `--fit`). Input-layer tensors such as Qwen4's n-gram table always stay on the CPU, and
  `lazy-mode` reads them on demand.
- Never set `override-tensor` together with `--fit`: fit then gives up (`common/fit.cpp`).
- Prompt processing benefits from large `ubatch` (CPU-held expert weights are sent to the GPU once per batch).
- With all expert layers in RAM (`n-cpu-moe` = all), the Unsloth build's MoE cache (`moe-cache-mib`) keeps the hot
  experts in VRAM; what VRAM is left after KV and compute buffers goes there.
- Qwen4 is a **hybrid** model (recurrent plus attention layers):
  - only the attention layers have a KV cache, so `q8_0` KV saves less than on a pure attention model; on Qwen4 the
    freed VRAM goes to the MoE cache (adopted 2026-12-17, KLD at the noise floor);
  - `--cache-reuse` and context shift are disabled by llama-server;
  - context checkpoints (`--ctx-checkpoints`, `--checkpoint-min-step`) are what makes prompt caching work.
