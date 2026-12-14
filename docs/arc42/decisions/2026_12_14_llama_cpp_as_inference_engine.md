# llama.cpp as the inference engine

Status: accepted

## Context

The workstation has a 16 GB GPU and 128 GB RAM. Current useful models (e.g. Qwen4-35B-A3B, 36 GB at 4-bit) don't fit
in VRAM. The engine must place parts of a model in RAM and on disk efficiently, support new architectures quickly,
and serve an OpenAI-compatible API.

## Decision Drivers

- *Models larger than VRAM*: MoE expert offload to the CPU, mmap/lazy loading of huge embedding tables.
- *Day-one support for new models*: Qwen4 (`qwen4exp`) was in llama.cpp master within days.
- *Single user*: throughput under many parallel users does not matter, latency for one user does.
- *Serving features built in*: web UI, OpenAI/Anthropic API, tool calls, router mode, speculative decoding, prompt
  cache.

## Considered Options

- **llama.cpp** (source build): GPU/CPU/disk splitting per tensor; GGUF quants down to 1–2 bit; fast new-arch support;
  llama-server covers UI, API and router. Its CLI changes often.
- **vLLM**: excellent multi-user throughput (paged attention, batching), but needs the model essentially in VRAM. CPU
  offload exists but is slow. Heavy Python stack. aihub-core uses it on a 96 GB GPU, which is not this hardware.
- **mistral.rs** (Rust): supports `qwen4exp` from GGUF, including the n-gram table and MTP. But CPU-placed MoE experts
  fail or crawl on x86 (#2492; #2557 measured 0.26 tok/s vs ~150 tok/s for llama.cpp), the fixes are unmerged, IQ
  quants are unsupported, the bus factor is about 1, and there is no release since 2026-10.
- **Ollama / LM Studio**: wrap llama.cpp but hide the build and flags that need control here.

## Decision

Use llama.cpp, built from source with CUDA (`CMAKE_CUDA_ARCHITECTURES=120`, `GGML_NATIVE=ON`), and integrate through
its binaries (llama-server, llama-cli, llama-bench, llama-fit-params, llama-perplexity). Prepare to call the unified
`llama` binary (`llama serve`, `llama bench`, available since 2026-05) instead, once it is the upstream default.

## Consequences

- Flag churn must be handled: pinned builds plus validation ([registry ADR](2026_12_14_toml_registry_rendered_to_llama_args.md)).
- mistral.rs stays a candidate second backend, to re-evaluate when its x86 CPU-MoE fixes land.
- CUDA toolkit install (`pacman -S cuda`) is a manual prerequisite.
