# Context and scope

## Business context

```
   user (terminal)                       API clients
        │  kachelctl …                   (browser chat UI, Hermes, coding agents,
        ▼                                 OpenWebUI, editor plugins, LiteLLM)
 ┌─────────────┐   admission coordinator        │ HTTP :8642
 │  kachelctl  │◀───────────────────────────────────────┘
 │             │──── forwards :8643 ──▶  llama-server (spawned, supervised)
 │             │──────────────────────▶  llama-cli (terminal chat, foreground)
 │             │──────────────────────▶  llama-perplexity (quality --kld)
 └──┬───────┬──┘
    │       │ HTTPS (hf API, file download)
    │       ▼
    │   Hugging Face Hub
    │ git/cmake/nvcc
    ▼
 github.com/ggml-org/llama.cpp
```

| Partner | Interface | Direction |
|---|---|---|
| User | CLI (`kachelctl <command>`), config files in the config dir (`~/.config/kachelctl`) | in |
| API clients | HTTP on `127.0.0.1:8642`: OpenAI `/v1/*`, Anthropic `/v1/messages`, web UI `/` | through kachelctl's admission coordinator, which gates generation requests and forwards everything else unchanged; in router mode or with `[server.proxy]` off, directly to llama-server |
| llama.cpp upstream | git (clone/fetch), CMake build | out |
| Hugging Face Hub | REST API (revisions, file list, LFS sha256), file download (Xet/HTTP) | out |
| NVIDIA driver | `nvidia-smi` / NVML for VRAM and device checks | out |
| systemd | `sd_notify`, journald, transient user units (`start`) | both |

## Scope

**In scope:** building llama.cpp, the model registry, downloads and verification, rendering launch commands,
supervising llama-server, terminal chat via llama-cli, status, benchmarks and quality checks, diagnostics
(`doctor`), systemd readiness, admission control for parallel requests (a bounded-hold coordinator in front of
llama-server, [ADR](../decisions/2026_12_17_kv_admission_coordinator.md)).

**Out of scope:**
- Inference itself.
- A general API gateway: multi-model routing is llama-server's router mode, and the coordinator is
  admission-only (it forwards everything it does not gate).
- Authentication beyond llama-server's `--api-key`.
- Multi-host or multi-GPU scheduling.
- A GUI (llama-server's web UI is the GUI).
- Model discovery or search.
- Containers and Nix.
