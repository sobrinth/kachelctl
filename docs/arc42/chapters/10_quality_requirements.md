# Quality requirements

## Quality scenarios

| Id | Quality | Scenario | Expected response |
|---|---|---|---|
| R1 | Reproducibility | A fresh install on the same machine after a disk loss, with the config dir restored from git: `build`, `pull`, `serve qwen4` | Same llama.cpp commit and flags. Byte-identical model files (sha256). Identical argv. |
| R2 | Reproducibility | A model repo is re-uploaded upstream | Nothing changes until `pull --update`. The lock diff then shows new sha256 and template hash. |
| S1 | Stability | `build --update` pulls an llama.cpp version that renamed a flag | `check` reports the flag before the next `serve`. The old build still exists and can be selected per model. |
| S2 | Stability | The desktop uses 1 GB more VRAM than when tuned | `--fit` with `fit-target` still loads, with a slightly different split. A pinned `n-cpu-moe` fails loudly, not silently slower. |
| E1 | Extensibility | Add a new model of a known architecture | One `models.toml` entry, `pull`, `serve`. No code change. |
| E2 | Extensibility | A model needs an unmerged llama.cpp PR | `[builds.pr-NNNN]` in `harness.toml`, `build --build pr-NNNN`, and `build = "pr-NNNN"` on that model only. |
| E3 | Extensibility | Try another engine (e.g. mistral.rs) | A new `Backend` impl, or the generic command-template backend. The registry format is unchanged. |
| T1 | Transparency | "Why is it slower than last month?" | `bench` history shows build, args and machine context for both runs. |
| O1 | Operability | Run in the background | `start` today (transient user unit); later `service install` + `systemctl --user enable --now`. Same command and config, logs in journald. |
| O2 | Operability | A client sends a model id that is not loaded (router) | It is loaded on demand. In single mode the server answers with the loaded model, and `status` shows which one it is. |

## Quality checks for model output

- `quality <model> --kld`: KL divergence against stored reference logits (llama-perplexity, fixed corpus in
  `~/models/.cache/kld`). The reference records the build that made it; a control run of the model as configured is
  always included: 0 on the reference's build (noise floor), the build's drift on a newer one. `--set` adds a variant
  (KV type), `--reference` compares against another model's logits (a bigger quant). Run after quant changes, KV type
  changes and llama.cpp updates.
- `quality <model> --prompts`: the suite in `prompts/quality.toml` on a real server with the model's own sampling
  (as clients see it), graded by regex or JSON validity where possible, answers saved for review. Verdict flips
  against the previous run are listed; single flips can be sampling noise.
