# Glossary

| Term | Meaning |
|---|---|
| **MoE** (mixture of experts) | A model whose feed-forward layers consist of many "experts", of which only a few run per token. Qwen4-35B-A3B: 256 experts, 8 routed + 1 shared active, ~3B parameters active per token. |
| **Expert offload / `n-cpu-moe`** | Keeping the expert weights of the first N layers in system RAM, computed on the CPU, while everything else runs on the GPU. |
| **`--fit`** | llama.cpp's automatic placement: chooses the GPU/CPU split (and context, if not set) to fit free VRAM minus `--fit-target`. |
| **GGUF** | llama.cpp's model file format: weights plus metadata (architecture, tokenizer, chat template, sampling defaults). It can be split into shards (`-0000N-of-0000M`). |
| **Quant** | Reduced-precision weights, e.g. `Q4_K_M`. Unsloth's `UD-*` quants mix precisions per tensor. |
| **n-gram / engram table (PLE)** | Qwen4's ~20B-parameter per-layer token embedding (`per_layer_token_embd`). An input-layer tensor: always on the CPU, read lazily from disk. |
| **MTP** | Multi-token prediction head. A small extra head that drafts upcoming tokens for speculative decoding (`--spec-type draft-mtp`). |
| **Speculative decoding** | A cheap drafter proposes tokens and the model verifies several at once. Faster when drafts are often accepted. |
| **Hybrid model** | A model mixing recurrent layers (e.g. gated delta-net) with attention layers. Only attention layers have a KV cache, and cache reuse/shifting is limited. |
| **KV cache** | Per-token attention state kept during a conversation. It grows with context length. |
| **Context checkpoint** | A saved state at a position in the prompt, which lets hybrid models resume from a shared prefix. |
| **Router mode** | llama-server without `-m`, serving several models from a preset INI, one child process per loaded model. |
| **Abliterated** | A community-modified model with the "refusal direction" removed from its weights. |
| **Model id** | The name of an entry in `models.toml`. Clients send it as `"model"`. |
| **Build** | A named llama.cpp build (`stable`, `pr-NNNN`) pinned to a commit in the lock. |
| **Lock** | `kachel.lock`: the pinned state of all builds and model files. |
| **Config dir** | `~/.config/kachelctl` (or `--config-dir`): `harness.toml`, `models.toml`, the lock and the bench history of one machine. |
| **Admission coordinator** | kachelctl's proxy on the public port: admits generation requests by exact token count so parallel slots cannot overflow the shared KV pool. |
| **MoE cache** | The Unsloth build's VRAM cache for hot experts of RAM-held expert layers (`moe-cache-mib`). |
| **Idle sleep** | `sleep-idle-seconds`: llama-server unloads the model when idle and reloads it on the next request. `kachelctl sleep` does it on demand (single model: `POST /sleep` via the build patch; router: `POST /models/unload`). |
