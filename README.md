# local-llm / kachelctl

Local LLM setup for this workstation (RTX 5070 Ti 16 GB, 128 GB RAM), built on llama.cpp.

- **kachelctl (Rust, phase 1a):** models live in [models.toml](models.toml), machine settings in [harness.toml](harness.toml).

  ```sh
  cargo install --path crates/kachelctl   # or: cargo run --release --
  kachelctl list                          # models, * = default
  kachelctl check                         # config vs. llama.cpp build and model files
  kachelctl serve [model] [--dry-run] [-- extra llama-server args]
  ```

  Chat UI and OpenAI-compatible API at http://127.0.0.1:8642. Ctrl+C stops it cleanly.
- **Phase 0 (bash):** [CHECKLIST.md](CHECKLIST.md): build llama.cpp (`scripts/build-llama.sh`), download
  models (`scripts/download.sh`), tuning (`scripts/autotune.sh`). `serve.sh` + `profiles/` still work, but
  `models.toml` is now the source of truth for model settings.
- **Architecture:** [docs/arc42](docs/arc42/README.md).
