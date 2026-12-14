# TOML model registry, rendered to llama.cpp arguments

Status: accepted

## Context

Each model needs: where its files come from, which files to load, what it can do, and how to launch it. llama-server's
router reads an INI preset with one section per model, where keys are flag names. That INI rejects unknown keys
(`common/preset.cpp`), so it cannot hold download sources, checksums or capabilities. llama.cpp renames flags often.

## Decision Drivers

- *One source of truth* per model, usable for single-model mode, router mode, llama-cli, benchmarks and exports.
- *No code change per flag*: llama.cpp adds and renames flags faster than a typed struct could follow.
- *Still validated*: typos and stale flags must be caught before launch.
- *No copy-paste for variants*.

## Considered Options

- **Router INI as source of truth**: native, but it cannot hold metadata and has no inheritance.
- **Typed struct per flag**: compile-time safety, but constant churn, and new flags cannot be used without a code
  change.
- **Typed TOML for metadata plus a free-form flag map, validated against the pinned build**.

## Decision

`models.toml` holds typed metadata (`source`, `files`, `build`, `capabilities`, `inherits`, `provenance`) and a
free-form `args` map using llama.cpp long flag names. Layering: global defaults, family (GGUF architecture) defaults,
the inheritance chain, the model, then the CLI. kachelctl renders this into argv (llama-server, llama-cli,
llama-bench, each with only the flags it supports) or into a generated router INI. Valid flags come from
`--completion-bash` of the pinned build. The format follows mistral.rs's "each key maps to a CLI flag" idea and
aihub-core's capability fields.

## Consequences

- Value errors (bad enums) are only caught by a spawn smoke test, not statically.
- Engine-specific arg tables (`args` for llama.cpp, later e.g. `mistralrs`) keep a second backend possible without a
  format change.
- The generated INI is an artifact in `~/.local/state`, never edited by hand.
