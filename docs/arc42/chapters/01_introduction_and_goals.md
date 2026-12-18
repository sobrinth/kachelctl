# Introduction and goals

## Requirements overview

kachelctl is a small command-line tool that turns one workstation into a dependable local LLM host. It **does not run
models itself**. It builds and pins [llama.cpp](https://github.com/ggml-org/llama.cpp), downloads and verifies model
files, starts llama.cpp's binaries with the right flags for each model, and measures how well they run.

What a user can do with it:

- **Chat in the terminal** with a model (`kachelctl run <model>`, using llama-cli).
- **Serve a model** with a web chat UI and an OpenAI/Anthropic-compatible API on one port (`kachelctl serve`, using
  llama-server). Clients include the browser, Hermes, coding agents, OpenWebUI and editor plugins.
- **Add a model** by writing a config entry (no code), then fetch it reproducibly (`kachelctl pull`).
- **Update** llama.cpp or a model on purpose, see what changed, and roll back.
- **Tune** the GPU/CPU split, batch sizes, context and sampling with recorded benchmarks instead of guessing.

### The problem

Running current open-weight models locally is mostly configuration work, and that configuration decays:

- **The engine changes fast.** llama.cpp ships several builds a day and renames flags (the speculative-decoding flags
  were renamed during 2026). New model architectures need a current build, sometimes an unmerged pull request.
- **Models are too big for the GPU.** A 35B MoE model in 4-bit (36 GB) has to be split across a 16 GB GPU, system RAM
  and disk. The right split depends on the model, the quant, the context size and the free VRAM.
- **Model files change.** Hugging Face repos are re-uploaded (template fixes, new quants) without new names.
- **Knowledge is scattered** across model cards, issues and forum posts, and gets lost once a working setup exists.

The bash scripts of phase 0 solved this for one model, but did not scale to many models, updates or verification;
kachelctl replaced them.

## Quality goals

| Priority | Goal | Meaning |
|---|---|---|
| 1 | **Reproducibility** | The same config dir (config + lock) produces the same llama.cpp build, the same model bytes and the same launch flags. |
| 2 | **Stability** | Nothing changes unless the user asks: no auto-update, no hidden state, no "last used settings". |
| 3 | **Extensibility** | New models, variants, llama.cpp builds and (later) engines are added through configuration. Qwen4 is just the first entry. |
| 4 | **Transparency** | Every launch shows the exact command. Every number comes from a recorded measurement. |
| 5 | **Operability** | Runs in the foreground or as a systemd user unit (`start`), the same supervisor either way. |

## Stakeholders

| Who | Expectation |
|---|---|
| Owner/operator (single user) | A setup that keeps working, is easy to extend, and is written in Rust in the owner's usual style. Others can reuse the tool with their own config. |
| API clients (Hermes, coding agents, OpenWebUI, editor plugins, later possibly aihub-core via LiteLLM) | A stable OpenAI-compatible endpoint: fixed port, stable model ids, `/health`, `/v1/models`, tool calls, `reasoning_content`. |
| Future self | Decisions and their reasons written down (this documentation). |
