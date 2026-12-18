# Architecture constraints

## Hardware and OS

The reference machine the tool is developed and tuned on. Other machines need their own config.

| Item | Value | Consequence |
|---|---|---|
| GPU | NVIDIA RTX 5070 Ti, 16 GB, Blackwell (sm_120) | Needs CUDA ≥ 12.8 and `CMAKE_CUDA_ARCHITECTURES=120`. Most current models must be split between GPU and CPU. |
| CPU | AMD Ryzen 9 7950X3D, 16C/32T, Zen 4, AVX-512, two CCDs (CPUs 0–7 + 16–23 have the 3D V-cache) | CPU-side MoE experts benefit from `GGML_NATIVE` and possibly thread pinning. |
| RAM | 128 GB DDR5 | Whole models fit in the page cache. Large MoE models are viable. |
| Disk | NVMe, LUKS, btrfs (`compress=zstd:1` on `/home`) | `~/models` has compression switched off. |
| OS | CachyOS (Arch), rolling, fish login shell | Toolchain (gcc, CUDA) moves. The build must record the versions it used. |
| Desktop | The GPU also drives the desktop (~1.3 GB VRAM, varies) | Free VRAM is not constant, so keep headroom (`--fit-target`). |

## Technical constraints

- **llama.cpp is the inference engine** ([ADR](../decisions/2026_12_14_llama_cpp_as_inference_engine.md)). Its CLI is
  the integration surface, and it is not stable.
- **Rust** for the harness, following the owner's conventions: edition 2024 workspace, `resolver = "3"`,
  `[workspace.dependencies]`, serde + toml with `deny_unknown_fields`, thiserror, tracing, tokio, reqwest with rustls,
  rustfmt max_width 110, clippy denying `unwrap_used`/`expect_used`/`panic`.
- **No root at runtime.** sudo needs a password, so installing CUDA and system tuning are documented manual steps.
- **Models are stored in `~/models`.**
- **Everything that defines a setup lives in its config dir** (`~/.config/kachelctl`, versioned on its own), the
  tool in this repo ([ADR](../decisions/2026_12_18_config_dir_outside_the_repo.md)). Model weights and build output
  live in neither.

## Conventions

- Model ids (`qwen4`, …) are lowercase-kebab and identical everywhere: config, API `model` field, CLI.
- Flags in config use llama.cpp **long** names without dashes (`ctx-size`, not `c`).
- The default port is **8642** ([ADR](../decisions/2026_12_14_default_port_8642.md)).
