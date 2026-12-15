# local-llm / kachelctl

Local LLM setup for this workstation (RTX 5070 Ti 16 GB, 128 GB RAM), built on llama.cpp. Models live in
[models.toml](models.toml), machine settings in [harness.toml](harness.toml), pinned versions (llama.cpp
commit, model file hashes) in `kachel.lock`. First-time setup and troubleshooting: [CHECKLIST.md](CHECKLIST.md).

```sh
cargo install --path crates/kachelctl            # into ~/.cargo/bin (again after every change)
ln -s ~/Projects/local-llm ~/.config/kachelctl   # find the config from any directory

kachelctl doctor                                 # toolchain, driver, GPU, builds
kachelctl build [--update|--ref R|--pr N]        # llama.cpp at the pinned commit (or move the pin)
kachelctl pull [model...] [--update]             # download + verify + pin model files
kachelctl list | check | inspect <model|file.gguf>

kachelctl serve [model] [--set key=value] [--dry-run] [-- llama-server args]   # one model
kachelctl serve --router                         # all downloaded models, switched per request
kachelctl run [model] [--set key=value] [-- llama-cli args]                    # chat in the terminal
kachelctl status                                 # server, model, speeds, MTP acceptance, VRAM
kachelctl ask "prompt" [--think off] [--effort high] [--temp 0.5] [-m model]   # one prompt, streamed
```

Chat UI and OpenAI-compatible API at http://127.0.0.1:8642 (model name = model id). Ctrl+C stops the
server cleanly. `--set` overrides an arg for one start (`--set n-cpu-moe=` removes it, so `--fit` decides the split).

Shell completion (model ids and builds come from the config): fish
`COMPLETE=fish kachelctl | source` (installed here in `~/.local/share/fish/vendor_completions.d/kachelctl.fish`);
bash/zsh likewise with `COMPLETE=bash` / `COMPLETE=zsh`.

Tuning scripts (until phase 3 replaces them): `scripts/autotune.sh [model]`, `scripts/bench.sh`,
`scripts/kv-compare.sh`. They read the model's settings from kachelctl (`config.sh: load_model`) and
start servers with `kachelctl serve --set ...`. Results: [docs/tuning](docs/tuning).

Architecture: [docs/arc42](docs/arc42/README.md).
