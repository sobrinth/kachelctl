# local-llm / kachelctl

Local LLM setup for this workstation (RTX 5070 Ti 16 GB, 128 GB RAM), built on llama.cpp.

- **kachelctl (Rust, phase 1):** models live in [models.toml](models.toml), machine settings in [harness.toml](harness.toml).

  ```sh
  cargo install --path crates/kachelctl   # into ~/.cargo/bin
  ln -s ~/Projects/local-llm ~/.config/kachelctl   # find the config from any directory
  kachelctl doctor                        # toolchain, driver, GPU, builds
  kachelctl build [--update|--ref R|--pr N]   # llama.cpp at the commit pinned in kachel.lock (or move the pin)
  kachelctl list                          # models, * = default
  kachelctl check                         # config vs. llama.cpp build and model files
  kachelctl serve [model] [--dry-run] [-- extra llama-server args]
  ```

  Chat UI and OpenAI-compatible API at http://127.0.0.1:8642. Ctrl+C stops it cleanly.
- **Phase 0 (bash):** [CHECKLIST.md](CHECKLIST.md): download
  models (`scripts/download.sh`), tuning (`scripts/autotune.sh`). `serve.sh` + `profiles/` still work (binaries from `kachelctl bin`), but
  `models.toml` is now the source of truth for model settings.
- **Architecture:** [docs/arc42](docs/arc42/README.md).
