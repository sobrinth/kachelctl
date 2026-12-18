# Architecture decisions

Decisions are recorded as ADRs in [`../decisions/`](../decisions/), named `YYYY_MM_DD_short_snake_summary.md`, with the sections Context, Decision Drivers, (Considered Options), Decision and Consequences ([template](../decisions/0000_00_00_template.md)). Reversing an ADR requires a new ADR that supersedes it.

| Date | Decision | Status |
|---|---|---|
| 2026-12-14 | [Default port 8642](../decisions/2026_12_14_default_port_8642.md) | accepted |
| 2026-12-14 | [GPU/CPU split: `--fit` with a pinned context, optional pinned split](../decisions/2026_12_14_fit_policy.md) | accepted |
| 2026-12-14 | [Flat model store in `~/models`, excluded from backups](../decisions/2026_12_14_flat_model_store_outside_backups.md) | accepted |
| 2026-12-14 | [llama.cpp as the inference engine](../decisions/2026_12_14_llama_cpp_as_inference_engine.md) | accepted |
| 2026-12-14 | [Lock file for llama.cpp builds and model files](../decisions/2026_12_14_lock_file_for_builds_and_models.md) | accepted |
| 2026-12-14 | [Rust workspace and crate stack](../decisions/2026_12_14_rust_workspace_and_crate_stack.md) | accepted |
| 2026-12-14 | [`serve` runs one model by default; router mode is opt-in](../decisions/2026_12_14_single_model_default_router_opt_in.md) | accepted |
| 2026-12-14 | [`serve` is a foreground supervisor, systemd-ready from the start](../decisions/2026_12_14_systemd_ready_foreground_supervisor.md) | accepted |
| 2026-12-14 | [Thin orchestrator: no in-process bindings, no API proxy](../decisions/2026_12_14_thin_orchestrator_no_bindings_no_proxy.md) | accepted; no-proxy part superseded 2026-12-17 |
| 2026-12-14 | [TOML model registry, rendered to llama.cpp arguments](../decisions/2026_12_14_toml_registry_rendered_to_llama_args.md) | accepted |
| 2026-12-15 | [`bench` measures a real llama-server, not llama-bench](../decisions/2026_12_15_bench_on_a_real_server.md) | accepted |
| 2026-12-17 | [KV admission coordinator: bounded-hold proxy in front of llama-server](../decisions/2026_12_17_kv_admission_coordinator.md) | accepted |
| 2026-12-18 | [The live config lives outside the repo; the repo ships examples and built-in prompts](../decisions/2026_12_18_config_dir_outside_the_repo.md) | accepted |
