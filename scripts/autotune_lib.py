#!/usr/bin/env python3
"""Helpers for scripts/autotune.sh (stdlib only; run with `python3 -I`).

Subcommands:
  cpumasks                         print "<vcache_mask> <other_mask> <n_per_ccd>" (empty if not an X3D-style CPU)
  pick-split  RESULTS              print "<n_cpu_moe> <n_ubatch>" of the best stage-1 config
  pick-tag    RESULTS PREFIX       print the best tag among benchmark rows whose tag starts with PREFIX
  score-tag   RESULTS TAG          print "<tg> <pp>" for a tag
  measure     URL VARIANT OUT PROMPTS LONGFILE RUNS    speed + prompt-cache test against a running server
  quality     URL OUTDIR PROMPTS   run the quality prompts, grade them, write answers to OUTDIR
  fit-layers  FILE                 print "<cpu_layers> <ngl>" from llama-fit-params output ("fail" if none)
  pick-ctx    CTXJSONL TOL [MIN]   print "<ctx> <kv> <n> <tg>": largest context >= MIN within TOL of the best tg
  report      DIR                  write DIR/summary.md
"""

import json
import os
import re
import statistics
import sys
import tomllib
import urllib.request
from collections import defaultdict
from pathlib import Path

TIE = 0.03  # results within 3% count as a tie


# ---------------------------------------------------------------------------- benchmark results
def load_rows(path):
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def scores(rows, key):
    """Group rows by key(row) -> {group: {"tg": tok/s, "pp": tok/s}} (failed rows excluded)."""
    acc = defaultdict(dict)
    for r in rows:
        if r.get("failed"):
            continue
        g = key(r)
        if g is None:
            continue
        kind = "tg" if r.get("n_gen", 0) > 0 else "pp"
        acc[g][kind] = r.get("avg_ts", 0.0)
    return {g: v for g, v in acc.items() if "tg" in v}


def best(sc, tie=TIE):
    """Highest tg; among results within `tie` of it, highest pp."""
    if not sc:
        return None
    top = max(v["tg"] for v in sc.values())
    tied = [g for g, v in sc.items() if v["tg"] >= top * (1 - tie)]
    return max(tied, key=lambda g: sc[g].get("pp", 0.0))


def cmd_pick_split(results):
    rows = [r for r in load_rows(results) if r.get("tag", "").startswith("split")]
    sc = scores(rows, lambda r: (r["n_cpu_moe"], r["n_ubatch"]))
    # ubatch mostly changes prompt speed: accept up to 5% less generation speed for faster prompts
    b = best(sc, float(os.environ.get("TG_TOLERANCE", "0.05")))
    if b is None:
        sys.exit("no successful stage-1 run")
    print(b[0], b[1])


def cmd_pick_tag(results, prefix):
    rows = [r for r in load_rows(results) if r.get("tag", "").startswith(prefix)]
    b = best(scores(rows, lambda r: r["tag"]))
    if b is None:
        sys.exit(f"no successful run for {prefix}")
    print(b)


def cmd_score_tag(results, tag):
    sc = scores([r for r in load_rows(results) if r.get("tag") == tag], lambda r: r["tag"])
    v = sc.get(tag, {})
    print(f'{v.get("tg", 0):.2f} {v.get("pp", 0):.2f}')


# ---------------------------------------------------------------------------- cpu topology
def cmd_cpumasks():
    base = Path("/sys/devices/system/cpu")
    l3 = {}
    for d in sorted(base.glob("cpu[0-9]*"), key=lambda p: int(p.name[3:])):
        cpu = int(d.name[3:])
        sib = (d / "topology/thread_siblings_list").read_text().strip()
        first = int(re.split(r"[,-]", sib)[0])
        if first != cpu:  # only the first SMT thread of each core
            continue
        size = (d / "cache/index3/size").read_text().strip() if (d / "cache/index3/size").exists() else "0K"
        l3.setdefault(size, []).append(cpu)
    if len(l3) != 2:
        print("")
        return
    def kib(s):
        return int(s.rstrip("KMG")) * {"K": 1, "M": 1024, "G": 1024 * 1024}.get(s[-1], 1)
    big, small = sorted(l3, key=kib, reverse=True)
    mask = lambda cpus: hex(sum(1 << c for c in cpus))
    print(mask(l3[big]), mask(l3[small]), len(l3[big]))


# ---------------------------------------------------------------------------- server requests
def chat(url, messages, think=None, temperature=None, max_tokens=None, timeout=1200):
    body = {"messages": messages}
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if think is not None:
        body["chat_template_kwargs"] = {"enable_thinking": bool(think)}
    headers = {"Content-Type": "application/json"}
    if os.environ.get("API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["API_KEY"]
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def cmd_measure(url, variant, out, prompts, longfile, runs):
    """Speed with fixed-length outputs (prose and code; MTP helps code more), plus prompt-cache check."""
    cfg = tomllib.loads(Path(prompts).read_text())
    runs = int(runs)
    chat(url, [{"role": "user", "content": "Hi"}], think=False, temperature=0, max_tokens=16)  # warm-up
    row = {"variant": variant}
    drafted = accepted = 0
    for key, label in (("speed", "tg"), ("speed_code", "tg_code")):
        if key not in cfg:
            continue
        msg = [{"role": "user", "content": cfg[key]["text"]}]
        vals = []
        for _ in range(runs):
            t = chat(url, msg, think=False, temperature=0, max_tokens=cfg[key]["max_tokens"]).get("timings", {})
            vals.append(t.get("predicted_per_second", 0.0))
            drafted += t.get("draft_n", 0) or 0
            accepted += t.get("draft_n_accepted", 0) or 0
        row[label + "_mean"] = statistics.mean(vals)
        row[label + "_stdev"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
    long_text = Path(longfile).read_text()
    lmsg = [{"role": "user", "content": long_text + "\n\nSummarize the text above in 5 bullet points."}]
    first = chat(url, lmsg, think=False, temperature=0, max_tokens=64).get("timings", {})
    second = chat(url, lmsg, think=False, temperature=0, max_tokens=64).get("timings", {})
    row.update(
        pp_long=first.get("prompt_per_second", 0.0),
        prompt_tokens=first.get("prompt_n", 0),
        prompt_tokens_cached_run=second.get("prompt_n", 0),
        mtp_accept=(accepted / drafted) if drafted else None,
    )
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    speeds = [row[k] for k in ("tg_mean", "tg_code_mean") if k in row]
    print(f"{statistics.mean(speeds):.2f}")  # decision value: mean of prose and code


def cmd_quality(url, outdir, prompts):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for p in tomllib.loads(Path(prompts).read_text()).get("prompt", []):
        r = chat(url, [{"role": "user", "content": p["text"]}], think=p.get("think"))
        m = r["choices"][0]["message"]
        answer = m.get("content") or ""
        thinking = m.get("reasoning_content") or ""
        t = r.get("timings", {})
        check = p.get("check", {})
        verdict, note = "manual", ""
        if "regex" in check:
            missing = [rx for rx in check["regex"] if not re.search(rx, answer, re.I)]
            verdict = "pass" if not missing else "fail"
            note = "missing: " + ", ".join(missing) if missing else ""
        elif check.get("json"):
            txt = answer.strip()
            fenced = txt.startswith("```")
            if fenced:
                txt = re.sub(r"^```[a-zA-Z]*\n|\n?```$", "", txt).strip()
            try:
                json.loads(txt)
                verdict, note = "pass", ("wrapped in code fence" if fenced else "")
            except json.JSONDecodeError as e:
                verdict, note = "fail", f"invalid JSON: {e}"
        (out / f'{p["id"]}.md').write_text(
            f'# {p["id"]}\n\n**Prompt:** {p["text"]}\n\n**Verdict:** {verdict} {note}\n\n'
            f'**Thinking tokens:** {len(thinking.split())} words, '
            f'{t.get("predicted_n", 0)} output tokens @ {t.get("predicted_per_second", 0):.1f} tok/s\n\n'
            f'## Answer\n\n{answer}\n\n<details><summary>Thinking</summary>\n\n{thinking}\n\n</details>\n'
        )
        results.append({"id": p["id"], "verdict": verdict, "note": note,
                        "output_tokens": t.get("predicted_n", 0)})
        print(f'{p["id"]:20s} {verdict:6s} {note}')
    (out / "results.json").write_text(json.dumps(results, indent=2))


# ---------------------------------------------------------------------------- context stage
def cmd_fit_layers(path):
    """Count expert layers llama-fit-params put on the CPU (partial layers as thirds: gate/up/down)."""
    txt = Path(path).read_text() if Path(path).exists() else ""
    ngl = re.search(r"-ngl (\d+)", txt)
    if not ngl:
        print("fail -")
        return
    ot = re.search(r'-ot "([^"]+)"', txt)
    layers = 0.0
    for part in (ot.group(1).split(",") if ot else []):
        m = re.match(r"blk\\\.(\d+)\\\.ffn_(.*)=CPU", part)
        if not m:
            continue
        names = set(re.findall(r"gate_up|gate|up|down", m.group(2)))
        if "gate_up" in names:
            names |= {"gate", "up"}
        layers += len(names & {"gate", "up", "down"}) / 3
    print(f"{layers:.2f} {ngl.group(1)}")


def cmd_pick_ctx(path, tolerance, ctx_min="0"):
    """Largest context (>= ctx_min) whose tg is within tolerance of the fastest result; if none is,
    the fastest result at ctx_min. f16 KV preferred unless the quantized cache is >3% faster."""
    rows = load_rows(path)
    if not rows:
        sys.exit("no context results")
    tol, cmin = float(tolerance), int(ctx_min)
    top = max(r["tg"] for r in rows)
    ok = [r for r in rows if r["ctx"] >= cmin and r["tg"] >= top * (1 - tol)]
    if not ok:
        at_min = [r for r in rows if r["ctx"] >= cmin]
        if not at_min:
            sys.exit("no result at the minimum context")
        smallest = min(r["ctx"] for r in at_min)
        ok = [r for r in at_min if r["ctx"] == smallest]
    best_ctx = max(r["ctx"] for r in ok)
    cands = [r for r in ok if r["ctx"] == best_ctx]
    pick = max(cands, key=lambda r: r["tg"])
    f16 = [r for r in cands if r["kv"] == "f16"]
    if f16 and f16[0]["tg"] >= pick["tg"] * 0.97:
        pick = f16[0]
    print(pick["ctx"], pick["kv"], pick["n"], f'{pick["tg"]:.2f}')


# ---------------------------------------------------------------------------- report
def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def cmd_report(d):
    d = Path(d)
    bench = load_rows(d / "bench.jsonl")
    server = load_rows(d / "server.jsonl")
    ctx = json.loads((d / "context.json").read_text()) if (d / "context.json").exists() else {}
    decisions = (d / "decisions.txt").read_text() if (d / "decisions.txt").exists() else ""
    md = [f"# Autotune report: {ctx.get('profile', '?')} ({ctx.get('date', '')})", ""]
    md += ["## Context", "", table(["key", "value"], [[k, v] for k, v in ctx.items()]), ""]

    md += ["## Stage 1: GPU/CPU split × prompt batch (llama-bench, depth 0)", ""]
    split = [r for r in bench if r.get("tag", "").startswith("split")]
    sc = scores(split, lambda r: (r["n_cpu_moe"], r["n_ubatch"]))
    failed = sorted({(r["n_cpu_moe"], r["n_ubatch"]) for r in split if r.get("failed")})
    rows = [[k[0], k[1], f'{v["tg"]:.1f}', f'{v.get("pp", 0):.0f}'] for k, v in sorted(sc.items())]
    rows += [[k[0], k[1], "doesn't fit", ""] for k in failed]
    md += [table(["n-cpu-moe", "ubatch", "tg tok/s", "pp tok/s"], rows), ""]

    for prefix, title in (("threads", "Stage 2a: threads / CPU pinning"), ("mem", "Stage 2b: memory modes")):
        rs = [r for r in bench if r.get("tag", "").startswith(prefix)]
        if rs:
            sc = scores(rs, lambda r: r["tag"])
            fails = sorted({r["tag"] for r in rs if r.get("failed")})
            rows = [[k, f'{v["tg"]:.1f}', f'{v.get("pp", 0):.0f}'] for k, v in sorted(sc.items())]
            rows += [[k, "failed", ""] for k in fails]
            md += [f"## {title}", "", table(["variant", "tg tok/s", "pp tok/s"], rows), ""]

    fit = d / "fit-choice.txt"
    if fit.exists() and fit.read_text().strip():
        tail = "\n".join(fit.read_text().strip().splitlines()[-8:])
        md += ["## What `--fit` chooses (llama-fit-params)", "", "```", tail, "```", ""]
    if server:
        md += ["## Stage 3: real server (context allocated, speed prompt)", ""]
        rows = []
        for r in server:
            if r.get("failed"):
                rows.append([r["variant"], r.get("reason", "failed"), "", "", "", "", ""])
                continue
            acc = r.get("mtp_accept")
            code = f'{r["tg_code_mean"]:.1f} ± {r["tg_code_stdev"]:.1f}' if "tg_code_mean" in r else "-"
            rows.append([r["variant"], f'{r["tg_mean"]:.1f} ± {r["tg_stdev"]:.1f}', code, f'{r["pp_long"]:.0f}',
                         r["prompt_tokens"], r["prompt_tokens_cached_run"],
                         f"{acc:.0%}" if acc is not None else "-"])
        md += [table(["variant", "tg prose tok/s", "tg code tok/s", "pp tok/s (long)", "prompt tok",
                      "2nd run prompt tok", "MTP accept"], rows), ""]
        md += ["*2nd run prompt tok* far below *prompt tok* means the prompt cache works.", ""]

    depth = [r for r in bench if r.get("tag") == "depth" and not r.get("failed")]
    if depth:
        by = defaultdict(dict)
        for r in depth:
            by[r.get("n_depth", 0)]["tg" if r.get("n_gen", 0) > 0 else "pp"] = r.get("avg_ts", 0.0)
        base = by.get(0, {}).get("tg")
        rows = [[k, f'{v.get("tg", 0):.1f}', f'{v.get("tg", 0) / base:.0%}' if base else "-", f'{v.get("pp", 0):.0f}']
                for k, v in sorted(by.items())]
        md += ["## Stage 5a: speed vs. filled context (llama-bench, q8_0 KV, split +3)", "",
               table(["context depth (tokens)", "tg tok/s", "vs empty", "pp tok/s"], rows), ""]
    ctxrows = load_rows(d / "ctx.jsonl")
    if ctxrows:
        srv = {r["variant"]: r for r in server if not r.get("failed")}
        rows = []
        for r in sorted(ctxrows, key=lambda r: (r["ctx"], r["kv"])):
            m = srv.get(r["variant"], {})
            rows.append([r["ctx"], r["kv"], r["fit_layers"], r["n"], f'{m.get("tg_mean", 0):.1f}',
                         f'{m.get("tg_code_mean", 0):.1f}', f'{m.get("pp_long", 0):.0f}'])
        md += ["## Stage 5b: context size (real server, tightest split that survived load)", "",
               table(["ctx", "KV", "--fit CPU layers", "n-cpu-moe used", "tg prose", "tg code", "pp long"], rows),
               "", "*tg* here is at a short context; combine with stage 5a for long conversations.", ""]

    q = d / "quality" / "results.json"
    if q.exists():
        res = json.loads(q.read_text())
        md += ["## Stage 4: quality (answers in `quality/`)", "",
               table(["prompt", "verdict", "note", "output tokens"],
                     [[r["id"], r["verdict"], r["note"], r["output_tokens"]] for r in res]), ""]

    if decisions:
        md += ["## Decisions and suggested models.toml lines", "", "```toml", decisions.strip(), "```", ""]
    (d / "summary.md").write_text("\n".join(md))
    print(d / "summary.md")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd, args = sys.argv[1], sys.argv[2:]
    fn = {
        "cpumasks": cmd_cpumasks, "pick-split": cmd_pick_split, "pick-tag": cmd_pick_tag,
        "score-tag": cmd_score_tag, "measure": cmd_measure, "quality": cmd_quality, "report": cmd_report,
        "fit-layers": cmd_fit_layers, "pick-ctx": cmd_pick_ctx,
    }.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    fn(*args)


if __name__ == "__main__":
    main()
