# Tuning log: qwen4 (Qwen4-35B-A3B, Unsloth UD-Q4_K_XL)

Newest first. This file holds the conclusions. Since 2026-12-15 every measurement is a record in
[bench/qwen4.jsonl](../../bench/qwen4.jsonl) (`kachelctl bench qwen4 --history`); the phase 0 runs (autotune,
kv-compare) live in `qwen4/<date>/`.

## 2026-12-17: Unsloth's llama.cpp fork, q8_0 KV, MTP and MoE cache for all qwen4 profiles

Started as a look at what the Strata engine does for Qwen4. Its gains come from the same places: more experts in VRAM
(compact KV, adaptive cache), MTP, and Qwen4-specific kernels. Unsloth's fork of llama.cpp has most of it, so the qwen4
models now use `build = "unsloth"` (release b13171-mix-b01aa90, source archive pinned by sha256).

Adopted profiles, `kachelctl bench`, 3 reps; "deep" is one load-gate run at temperature 1 (MTP makes it vary: ud gave
140 to 177 in three runs with slightly different caches):

| profile | ctx | moe-cache-mib | MTP | prose | code | edit | deep (prompt length) | peak VRAM |
|---|---|---|---|---|---|---|---|---|
| qwen4 | 128k | 6144 | yes | 193 | 202 | 345 | 147 (85k) | 15.4 GB |
| qwen4-agent | 96k, 2 slots | 5632 | yes | 179 | 190 | 333 | 135 (64k) | 14.7 GB |
| qwen4-long | 256k | 3584 | yes | 141 | 151 | 279 | 114 (170k) | 14.9 GB |
| qwen4-vision | 128k | 4608 | yes | | | | 142 (85k) | 15.4 GB |
| qwen4-abliterated-ud | 128k | 6144 | yes | 191 | 193 | 393 | 162 (85k) | 15.6 GB |
| qwen4-abliterated-agent | 256k, 2 slots | 4608 | no | 131 | 125 | 307 | 105 (170k) | 15.0 GB |

What each step gives (qwen4-abliterated-ud, 128k):

| build | KV | MTP | cache | prose | code | edit | deep (85k) |
|---|---|---|---|---|---|---|---|
| stable | f16 | no | 6144 | 120 | 115 | 243 | 94 |
| unsloth | f16 | no | 6144 | 151 | 145 | 352 | |
| stable | q8_0 | no | 7680 | 125 | 120 | 257 | |
| stable | q8_0 | yes | 6656 | 154 | 163 | 256 | 115 |
| unsloth | q8_0 | no | 7680 | 156 | 151 | 398 | 111 |
| unsloth | q8_0 | yes | 6656 | 206 | 212 | 418 | 177 |

- **q8_0 KV is fine; the f16-only rule of 2026-12-15 was a misreading.** f16 KV with `ubatch-size = 512` instead of
  2048, a change that loses nothing, gives KLD 0.0335 / same top 95.5% / PPL x1.0134 against the f16 reference; q8_0
  gives 0.0321 / 95.6% / x1.0097. About 0.03 is this model's noise floor (small rounding changes flip expert and
  sparse-attention picks). The unsloth build: 0.0311 with f16, 0.0310 with q8_0. Judge changes against such a harmless
  perturbation, not against the control's 0.
- **The abliterated UD file has the MTP head inside** (41 layers). The separate `mtp-*.gguf` was never needed.
- Rejected: `moe-cache-cpu-share = 0.5` (-10%, PCIe 5 x16 uploads faster than the CPU computes); `kv-resident = 32768`
  (+4% on short prompts, but 82 tok/s at 85k); `spec-draft-n-max = 3` (-11% prose); upstream master `ce045362e`
  (+2-3%).
- MTP at 256k needs `spec-draft-n-ubatch = 256`, its compute buffer (1.8 GB) does not fit otherwise.
- Prompt suite 6/6 on qwen4 and qwen4-abliterated-agent; qwen4-vision describes a test image correctly.
- Later the same day: `qwen4-fast` and `qwen4-long` removed, `qwen4-agent` changed to the layout of
  qwen4-abliterated-agent (256k, no MTP, cache 4608), so its row above is the old 96k profile. `qwen4-abliterated-ud` moved to 256k with the args of the removed
  `qwen4-long` (row above); its own rows are the old 128k layout.
  Measured after the change (prose / code / edit): qwen4-agent 129 / 122 / 287, 101 after 170k; qwen4-abliterated-ud
  141 / 143 / 309, 117 after 235k; both peak at 14.9 GB, prompt suite 6/6.
- Back to upstream: `build = "stable"` in models.toml. The args work on both builds.

## 2026-12-16: MoE cache for qwen4-abliterated-ud (1 slot, 128k: decode ×2.2)

The agent profile's result applied to the single-slot profile: `MODEL=qwen4-abliterated-ud scripts/tune-context.sh`, 3
reps each ([history](../../bench/qwen4-abliterated-ud.jsonl)).

| ctx / n-cpu-moe / moe-cache-mib | prose | code | edit | prompt | peak VRAM, load gate |
|---|---|---|---|---|---|
| 128k / 28 / 0 (before) | 53.8 | 52.9 | 208.4 | 2922 | |
| 128k / 40 / 5120 | 117.5 | 107.8 | 227.9 | 2354 | not run |
| **128k / 40 / 6144 (adopted)** | 118.2 | 113.7 | 240.8 | 2424 | 14.7 GB |
| 256k / 40 / 2048 | 83.8 | 83.6 | 196.5 | 2316 | 14.2 GB |

Prompt processing is 17% slower, everything else faster; 102 tok/s after an 85k prompt. 128k stays: 256k would cost 28%
of the generation speed. The official-quant profiles (`qwen4` and its children, with MTP) do not use the cache yet:
untested.

## 2026-12-16: 256k context for qwen4-abliterated-agent (KV on the GPU, all experts behind the MoE cache)

`scripts/tune-context.sh`, 3 reps each ([history](../../bench/qwen4-abliterated-agent.jsonl)). "vs base" compares
prose + code with the 96k baseline of the same run, because the runs differ by ~4%.

| ctx / n-cpu-moe / moe-cache-mib | prose | code | edit | prompt | vs base | peak VRAM, load gate |
|---|---|---|---|---|---|---|
| 96k / 31 / 2048 (before) | 106.8 | 104.1 | 255.5 | 2710 | | |
| 96k / 40 / 6144 | 124.3 | 118.2 | 247.9 | 2425 | +15% | 14.4 GB |
| 160k / 40 / 4096 | 111.8 | 105.5 | 225.9 | 2345 | +3% | 14.7 GB |
| 96k / 31 / 2048 (second baseline) | 102.5 | 99.7 | 243.2 | 2604 | | |
| **256k / 40 / 2048 (adopted)** | 82.1 | 82.1 | 193.8 | 2206 | −19% | 15.1 GB |
| 256k / 40 / 1536 | 75.4 | 76.1 | 185.3 | 2162 | −25% | 15.1 GB |

- **Load gate** (a prompt of 65% of the pool, then that conversation continued next to a second one of 20%): generation
  after the deep prompt 100 / 86 / 75 tok/s at 64k / 106k / 170k. At 256k with both running: 46 tok/s for the second
  conversation, 18 for the long one, which waits while the 52k prompt is read. No OOM. Prompt suite at 256k: 6 of 6
  graded prompts pass (160k not run).
- **KV in RAM** (`kv-offload = false`) is out: 11.6 tok/s at 96k, 5.0 at 256k; 512k fails on 4.7 GB of compute buffers.
- **512k** does not fit on the GPU: f16 KV takes about 25 KiB per token, 12.5 GB.
- Decision: 256k. Longer agent sessions are worth the −19%, and both slots share the pool.
- Pitfall: a background client (`opencode serve`) kept sending requests to port 8642 and halved several results. Those
  records were removed; the script now uses its own port and flags reps that differ by more than 10%.

## 2026-12-16: MoE weight cache for qwen4-abliterated-agent (decode +75%)

`scripts/tune-serving.sh` against the agent config (2 slots, 96k): prompt-cache size, ubatch, then an
n-cpu-moe × moe-cache-mib matrix, 3 reps each ([history](../../bench/qwen4-abliterated-agent.jsonl)). Decode
was bound by the CPU-resident experts; caching hot experts in VRAM beats static layer placement.

| n-cpu-moe / moe-cache-mib | tg | code | edit | prompt | VRAM |
|---|---|---|---|---|---|
| 28 / 0 (control) | 59.0 | 58.7 | 212.5 | 2767 | 12.7 GB |
| 30 / 0 | 55.2 | 56.3 | 203.8 | 2637 | 11.8 GB |
| 30 / 1024 | 86.6 | 87.6 | 236.2 | 2660 | 12.8 GB |
| 31 / 0 | 54.7 | 55.4 | 201.0 | 2609 | 11.3 GB |
| 31 / 1024 | 84.6 | 86.3 | 230.9 | 2617 | 12.3 GB |
| **31 / 2048 (adopted)** | **103.2 ±0.8** | **100.2** | **248.2** | **2641** | **13.4 GB** |

28 / 1024, 28 / 2048 and 30 / 2048 failed — CUDA OOM under load, `cudaMalloc` OOM at startup, server dead
mid-run: the 28-row split leaves no headroom for the cache under load. 31 / 1024 shows more cache kept
helping; 31 / 2048 wins, stable over 3 reps: tg +75% over the 59 tok/s control, pp −4.6% (draft acceptance
dips 0.95 → 0.90 with the cache on, decode still jumps). Fallback if a gate fails: `moe-cache-mib = 1024`
(84.6 tg).

`ubatch-size = 4096` failed under load (bigger compute buffers; VRAM is the bind). `cache-ram` 8 → 16 GiB:
the scenario shows no regression (revisits still process 4 tokens), adopted for the eviction headroom longer
agent sessions need. Both land in models.toml (`cache-ram` in `[defaults.args]`).

Concurrent gate (tune-agent.sh step 3, run from inside a session): no OOM, peak 15359 MiB of 16303, server
healthy afterwards. Both answers were squeezed short: the test document alone tokenizes to 59,825 tokens
(the script's bytes/4 estimate says ~48k) and 2 × 60k > the 96k unified pool, so full-output concurrency on
it was never possible (pre-existing — documented under the old config too); testing from inside the session
added ~28k more context to the pool. The VRAM evidence passes the gate; the quality suite is the remaining gate.

Runtime alternatives, researched and deferred (user decision: measure the cheap options first): the model uses
the new `qwen4exp` arch, supported by the pinned build (`fdbe49388`), which also contains the sparse-attention
merges #33007/#33682 with no user-facing flag to test; ik_llama.cpp and KTransformers attack the same
CPU-expert bottleneck differently; vLLM / SGLang / ExLlama are parked unmeasured. KV q8_0 (with the
sparse-FA fallback question, KLD 0.033) is worth revisiting only if VRAM pressure stays binding.

## 2026-12-16: qwen4-abliterated-agent (2 slots, 96k, Qwara UD-Q4_K_M)

*Superseded the same day by the MoE-cache entry above: n-cpu-moe 31 + `moe-cache-mib 2048` decodes 103 vs 59
tok/s. The sweep below stands as the record for static layer placement.*

Agent profile of qwen4-abliterated-ud (`scripts/tune-agent.sh`; history in
[bench/qwen4-abliterated-agent.jsonl](../../bench/qwen4-abliterated-agent.jsonl)), split sweep on a real server,
3 reps each:

| n-cpu-moe | prose | code | edit | prompt | VRAM |
|---|---|---|---|---|---|
| **28 (adopted, inherited)** | 58.8 | 59.9 | 219.2 | 2497 | 12.7 GB |
| 29 | 59.0 | 59.9 | 213.9 | 2452 | 12.2 GB |
| 30 | 58.5 | 58.4 | 209.3 | 2423 | 11.8 GB |
| 31 | 56.4 | 56.3 | 203.9 | 2391 | 11.3 GB |

28 and 29 are a tie within noise; keep 28, 29 is the first step on "out of memory" (−0.45 GB, code −2.5%).
Unlike qwen4-agent, the second slot did **not** force the split up: the abliterated quant's larger GPU footprint
was the binding constraint at 1 slot, and 2 × ~59k-token prompts peaked at 14.7 of 16.3 GB (desktop included)
without OOM — but that overflowed the 96k pool, so concurrent generation speed is unmeasured. Prompt suite
(`quality --prompts`): all 6 graded prompts pass incl. `tools-parallel` (3 calls) and `tools-nothink`; the
tool suite ran with both slots up.

## 2026-12-15: qwen4-abliterated-ud (Qwara UD-Q4_K_M)

| variant | prose | code | edit | prompt | VRAM |
|---|---|---|---|---|---|
| qwen4 args + separate MTP head (Q8_0, `draft`), n-cpu-moe 31 | out of VRAM at load | | | | |
| same, n-cpu-moe 33 | out of VRAM under load | | | | |
| MTP head experts on CPU (`spec-draft-cpu-moe`), n-cpu-moe 32 | 53.0 | 59.8 | 213.6 | 2183 | 13.7 GB |
| no MTP (`spec-type = ngram-mod`), n-cpu-moe 31 | 54.4 | 54.5 | 199.4 | 2420 | 11.8 GB |
| **no MTP, n-cpu-moe 28** (adopted) | 58.3 | 58.9 | 212.6 | 2851 | 13.2 GB |

The sidecar MTP head loads as a separate draft model with its own context, unlike the embedded head of the
official quant. Prompt suite 6/6 and both tool-call prompts pass. German: 1 of 5 answers (and the suite answer)
contained stray Chinese tokens at temperature 1, qwen4 0 of 5; English clean on both.

## 2026-12-15: agent harness use

Details in [docs/agents.md](../agents.md). Tool calls (parallel, streamed, OpenAI and Anthropic API) parse
cleanly; the prompt cache works in tool loops; speed holds to 100k tokens (~2700 tok/s prompt, 55-65 tok/s
generation). Fixed: client effort levels `medium`/`minimal`/`max` failed every request (`effort_aliases`), `/slots`
polling kept the server awake. New `qwen4-agent`: 2 slots, 96k context, n-cpu-moe 31: same single-request speed,
two at once 39 + 36 tok/s, peak 13.1 GB. At 128k it needed n-cpu-moe 32 (-5% code) and still crashed (CUDA OOM)
in the first opencode run once the desktop used 2.4 GB VRAM. f16 KV = 1.3 GB per 32k tokens. opencode 2.5.1 works
(read-only and edit+test tasks, see docs/agents.md).

## 2026-12-15: serving features (phase 4) on llama.cpp `fdbe49388`

Speed workloads now use three different prompts per workload (one per rep) plus a file-edit prompt: `ngram-mod`
keeps its n-gram pool across requests, so repeating an identical generation inflated later reps (code ±13.6).

| feature | measured | decision |
|---|---|---|
| speculative decoding (`bench --sweep spec-type=…`) | no speculation 55 prose / 55 code / 55 edit; MTP 62 / 75 / 78; **MTP + `ngram-mod` 62 / 73 / 212** (edit ×2.8); MTP + `ngram-simple` code −6%; `ngram-mod` alone 54 / 53 / 190 (prose −10%, code −25%) | **adopted `draft-mtp,ngram-mod`** (`bench --apply`) |
| MTP draft length `spec-draft-n-max` 1 / 2 / 3 | 1: prose +6%, code −5%; 3: prose −3%, code +4%, edit +14%; prose varies ±4% between runs | keep 2 |
| prompt cache, next turn / regenerate (`bench --scenario cache`, ~13.6k-token documents) | 28 / 4 tokens processed | defaults are right |
| edit the first message, return to an earlier conversation | 2053 / 2126 tokens processed: the checkpoint is taken one ubatch before the end of the prompt (ubatch 1024 → 1029) | keep ubatch 2048 (1024 would save 0.2 s here but costs 2 s on every cold 13k prompt) |
| `checkpoint-min-step` 8192 / 2048 / 512 | no difference | default |
| `cache-ram` (default 8 GiB) | 8 distinct 13.6k-token conversations fit without eviction; revisiting any processes 4 tokens | default |
| `sleep-idle-seconds` | asleep: llama-server 258 MiB VRAM (from 13.5 GB), 1.1 GB RAM; first request after sleep 6.7 s instead of 0.6 s; the prompt cache is lost | **enabled, 900 s** (harness `[args]`, user decision). Upstream discards the RAM prompt cache on wake (rebuilt in `load_model`; it stays allocated while asleep, RSS ~2 GB): both cached documents re-processed in full after waking |
| slot save/restore (`kachelctl slot`) | 13.6k tokens: 670 MB file, save 0.1 s, restore 0.07 s, then 4 tokens processed instead of 13.6k (5 s); works across a restart | enabled by `serve` (`server.slots`) |

## 2026-12-15: kachelctl baseline on llama.cpp `fdbe49388`

First runs of `kachelctl bench` / `quality` (real server, models.toml config: n-cpu-moe 31, MTP, f16 KV, 128k):

- Speed: prose **65.3 / 66.0** tok/s, code **76.3 / 76.7**, prompt ~2590 tok/s, MTP acceptance 74%, load 7 s,
  13.5 GB VRAM. Two runs a minute apart differ by ≤1% (stdev of the 3 reps ≤0.7): with `load-mode none` the noise
  of the mmap days is gone, so differences above ~3% are real.
- Split: `n-cpu-moe=26` runs out of VRAM at load (KV cache allocation); **32 is 8% slower on code** (70.4) and 3%
  slower on prose than 31.
- KLD (`quality --kld`, the kv-compare reference adopted): control 0 / PPL ×1.0046, q8_0 KV 0.0321 / 95.6% same top.
  Identical to kv-compare.
- Prompt suite: 4 of 4 graded prompts pass (reasoning with and without thinking, facts, JSON in a code fence).
- Note: the AMD X3D driver is in `frequency` mode (the scheduler prefers the non-V-cache CCD). Recorded with every
  run; `cache` mode is an untested comparison.

## 2026-12-15: KV re-check on llama.cpp `fdbe49388` (build `stable-fdbe493884ea`)

`kv-compare.sh` with a fresh f16 reference from this build ([logs](qwen4/kv-compare_2026-12-15_0955/)):
f16 control KLD 0.000000 / same top 100%; **q8_0 KLD 0.0321, same top 95.6%, PPL ratio 1.010**: unchanged from
build 13314 (0.0324 / 95.6%). The fallback is still taken for quantized KV, so f16 stays. (The control's PPL ratio
1.0046 with KLD 0 is identical in every run: an offset of the stored reference, not a difference.)

## 2026-12-15: KV cache type, KL divergence (`scripts/kv-compare.sh`, 4 × 8k-token chunks of docs + C++)

*The conclusion (f16 only) is superseded, see 2026-12-17: the 0.03 is the noise floor.*

| run vs f16 reference | mean KLD | same top token | PPL ratio |
|---|---|---|---|
| f16 (control) | 0.000000 | 100.0% | - |
| q8_0 | 0.0321 | 95.6% | 1.010 |
| K f16 / V q8_0 | 0.0324 | 95.4% | 1.008 |
| K q8_0 / V f16 | 0.0315 | 95.4% | 1.010 |
| **f16, `LLAMA_KV_ROWS_DISABLE=1`** | **0.0332** | **95.6%** | 1.009 |

Every non-f16 variant drifts by the same amount, and so does f16 with the fused path switched off: the cause is not
KV precision but the code path. Qwen4's sparse attention has a fused path (flash attention over the selected K/V rows,
`ggml_flash_attn_ext_rows`) and a dense-mask fallback; the fused path is probed at context creation with the actual KV
types, and apparently only f16 passes (build 13314). The fallback predicts worse (PPL 2.415 vs 2.392).
This explains the German code-switching and the weaker Rust answer in the q8_0 quality run.

Decision: **f16 KV everywhere.** `qwen4`: 128k, `N_CPU_MOE=31` (~64 prose / 73 code tok/s);
`qwen4-long`: 256k, `N_CPU_MOE=38` (~57 / 65). Re-check q8_0 after llama.cpp updates (worth an upstream issue:
fused vs fallback sparse attention disagree by KLD 0.033).

## 2026-12-14: stage 5, context size ([report](qwen4/2026-12-14_2334/summary.md))

**Speed vs. filled context** (llama-bench, no MTP, q8_0 KV, 30 CPU layers): tg 61 → 62 → 58 → 58 tok/s at depth
0 / 16k / 64k / 127k; pp 4342 → 3432. Sparse attention (indexer picks top 2048 tokens; 30 of 40 layers recurrent):
a full context costs ~5% generation speed.

**Context × KV type, MTP on**, tightest split that survived a real server under load:

| ctx | KV | n-cpu-moe | prose | code | pp long | MTP accept |
|---|---|---|---|---|---|---|
| 64k | f16 | 26 | 70 | 78 | 2996 | 69% |
| 64k | q8_0 | 25 | 77 | 90 | 3054 | 77% |
| 128k | f16 | 30 | 64 | 73 | 2763 | 69% |
| **128k** | **q8_0** | **27** | **70** | **82** | 2925 | 74% |
| 256k | f16 | 37 | 57 | 65 | 2416 | 74% |
| 256k | q8_0 | 33 | 62 | 69 | 2585 | 74% |

`llama-fit-params` (without MTP, 1.5 GB margin) predicted the tightest MTP split within −1..+2 layers (64k/f16: 27 vs
26, 256k/q8_0: 31 vs 33, others exact). Autotune now starts its search one layer below fit's estimate (was three).

Decisions:
- *(superseded 2026-12-15, see KV cache section: f16 only)* **`qwen4`: 128k, q8_0 KV, `N_CPU_MOE=28`** (tightest 27 + 1 margin): same speed as the old 64k/f16 profile.
- **`qwen4-long`: 256k, q8_0 KV, `N_CPU_MOE=34`**: −12% prose, −16% code vs `qwen4`. Separate profile rather than
  default because of that.
- 256k with f16 (−19%/−21%) not used.
- Open: q8_0 KV quality. Its higher MTP acceptance may be sampling noise; check with stage 4 (`--stages 4`).

## 2026-12-14: stage 3 re-run 2, MTP ([report](qwen4/2026-12-14_2325/summary.md))

| variant | tg prose | tg code | pp long |
|---|---|---|---|
| `--fit` | 59.8 | 60.1 | 3101 |
| pinned 24 | 66.7 | 66.6 | 3238 |
| **MTP, pinned 26** | **72.4** | **80.4** | 3015 |

MTP adopted (+9% prose, +21% code, −7% prompt speed). 24 + MTP does not start, 26 crashed under load in the previous
run and survived here: the edge. Profile uses **27** (one layer margin) until stage 5 measures it per context size.

## 2026-12-14: autotune stage 3 re-run ([report](qwen4/2026-12-14_2311/summary.md))

Confirms run 2: pinned 24: 63.4 / 64.3 tok/s (prose/code) vs `--fit` 59.4 / 59.1. MTP with pinned 24 OOM'd at
start; with 26 it started, then crashed on the first request: the cuBLAS workspace is allocated lazily
(`cudaMalloc ... cublas_workspaces: out of memory`), so "the server started" is not "it fits". Autotune now counts a
crash under load as a failure and keeps stepping up (24..30, then `--fit`). Next: stage 5 (context size) and MTP.

## 2026-12-14: autotune run 2 ([report](qwen4/2026-12-14_2259/summary.md))

Measurements are trustworthy now: control re-run drift 1.3% (run 1: 13%), thanks to `load-none`. Caveat: the same
config measured 69.2 tok/s in stage 1 and 65.4 a few minutes later in stage 2 (~5%, possibly thermal), so
differences under ~5% count as ties.

| Finding | Decision |
|---|---|
| ubatch 2048 vs 512: pp 4540 vs 2374 (×1.9), tg 69.2 vs 69.3 | **adopted** `UBATCH=2048 BATCH=4096` |
| real server, 64k ctx: pinned `n-cpu-moe` 24: 64.0 tok/s (prose and code) vs `--fit` 59.6; `--fit` now offloads from layer 13.5 (bigger batch buffers) | **adopted** `N_CPU_MOE=24` (+7%, and the same on every start) |
| threads: 16 / 16 pinned / 8 V-cache / 8 other CCD all within 64.3–67.1 | **keep 16 threads, no pinning**; run 1's V-cache "win" was noise |
| lazy-mode off: tg same, pp +2.5%, +11.5 GB resident RAM | keep `on` (within noise) |
| mmap vs load-none re-confirmed: pp 2623 vs 4416 | `LOAD_MODE=none` stays |
| MTP: server OOM'd with pinned 24 + MTP buffers (~620 MB) | open: autotune now retries MTP with +2/+4 CPU layers |

## 2026-12-14: autotune run 1 ([report](qwen4/2026-12-14_2243/summary.md))

**Measurement noise:** the identical config (8 threads on the V-cache CCD, mmap) gave 75.1 and 66.1 tok/s one minute
apart; within-run stddev was only ±0.3–0.9. Across separate mmap'd llama-bench runs tg scatters 66–75 tok/s, so
differences below ~13% between mmap runs are not evidence. Likely cause (unverified): page mapping differs per mmap load.

| Finding | Decision |
|---|---|
| `--load-mode none`: pp 2355 vs ~1100 tok/s (×2.2), tg at the top of the range | **adopted** (`LOAD_MODE=none` in the profile) |
| `--fit` 66.2 tok/s vs pinned `n-cpu-moe` 24: 60.2 (22 OOMs once the 64k KV cache is allocated) | **keep `--fit`**; it places ~22.5 layers on the CPU (part of layer 17 plus 18–40) |
| Prompt cache: 2nd identical long prompt processed 4 of 4131 tokens | works as is |
| 8 threads pinned to V-cache CCD (75.1) vs 16 threads (69.4) | open: within mmap noise, re-measure with `load-none` |
| ubatch 512 vs 2048 | open: measured without `load-none` |
| MTP: +3% prose tg (68.3 vs 66.2), −13% pp, 61% accepted; in the quality run with MTP on: code 75, JSON 95, German 56 tok/s | open: re-measure with the new code speed prompt |
| Quality: reasoning (300), cantons, JSON all pass; JSON wrapped in a code fence | fine |
| Thinking is long: 1694 tokens for the canton question, 6908 for the Rust function | consider `REASONING_EFFORT=low` / `qwen4-fast` for everyday use |

Script fixes after this run: memory mode applied in every stage (stage 1 ran without it), control re-run with drift
warning, code speed prompt for MTP.

## 2026-12-14: baseline (first start, untuned)

- llama.cpp build 13314 (`1c67757a4`), CUDA 13.5, gcc 16.2.1, driver 620.85.02
- `./serve.sh` defaults: `--fit on --fit-target 1536`, ctx 65536, f16 KV, ubatch 512, 16 threads, lazy-mode on, MTP off
- Load: 3.8 s (file in page cache right after download)
- `--fit` placed some expert layers on the CPU by itself (log: "tensor overrides to CPU are used with mmap"); exact split not logged
- The MTP head (`blk.40.nextn.*`) is part of the GGUF; unused while MTP is off
- **Generation: 61.1 tok/s** average over 2572 tokens (64 → 59 tok/s as the context filled to 2.6k); browser chat, thinking on
- Prompt speed not measured yet (31-token prompt only)

Next: `scripts/autotune.sh` (split × ubatch, threads/pinning, memory modes, MTP, quality).
