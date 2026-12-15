"""Check the six pre-registered predictions in HYPOTHESES.md against the finished runs.

    uv run python studies/transit/analyze.py > studies/transit/results.txt

Writes studies/transit/results.json too. Rule applied before any number: a run that ended at the reply cap
("limit") counts as a fail even if a later reply answered correctly (HYPOTHESES.md, "Reply cap").
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from forkmap import load
from forkmap.analysis import describe_fork, variant_maps
from forkmap.compare import aa_split, compare
from forkmap.stats import by

HERE = Path(__file__).parent
SAMPLED = ["qwen3:8b/loop", "qwen3:8b/grounded", "llama3.1:8b/loop"]
out: dict = {}


def say(*a):
    print(*a, flush=True)


runs = load(sorted((HERE / "runs").glob("*.jsonl")))
flipped = [r for r in runs if r.end == "limit" and r.passed]
for r in flipped:
    r.passed = False
out["limit_passes_scored_as_fail"] = [(r.variant, r.task, r.run) for r in flipped]
V = by(runs, lambda r: r.variant)

say("== Runs")
for v, vr in sorted(V.items()):
    ends = Counter(r.end for r in vr)
    p = sum(bool(r.passed) for r in vr)
    say(f"  {v:22} {len(vr):5} runs  pass {p/len(vr):.3f}  ends {dict(ends)}")
    out.setdefault("runs", {})[v] = {"n": len(vr), "pass": p / len(vr), "ends": dict(ends)}
say(f"  capped runs that a retry rescued, scored as fails: {len(flipped)} "
    f"({', '.join(sorted({f'{r.variant} {r.task}' for r in flipped}))})")

maps = {lvl: variant_maps([r for r in runs if r.variant in SAMPLED], level=lvl) for lvl in ("args", "tool")}

# 1. paths multiply
say("\n== 1. Paths multiply: qwen3:8b/loop tasks with 2+ distinct paths (need >= 1/3)")
for lvl in ("args", "tool"):
    ms = maps[lvl]["qwen3:8b/loop"]
    k = sum(m.n_paths >= 2 for m in ms)
    say(f"  {lvl:5} {k}/{len(ms)} = {k/len(ms):.2f}   median paths {sorted(m.n_paths for m in ms)[len(ms)//2]}")
    out.setdefault("h1", {})[lvl] = {"tasks": len(ms), "multi": k, "held": k / len(ms) >= 1 / 3}

# 2 + 3. decisive forks and their depth
for lvl in ("args", "tool"):
    say(f"\n== 2/3. Decisive forks at {lvl} (Holm p < 0.05), three sampled variants")
    dec = [(v, f) for v in SAMPLED for m in maps[lvl][v] for f in m.forks if f.p_adj < 0.05]
    n_forks = {v: sum(len(m.forks) for m in maps[lvl][v]) for v in SAMPLED}
    tasks = sorted({f.task for _, f in dec})
    shallow = sum(f.depth <= 1 for _, f in dec)
    say(f"  forks tested per variant: {n_forks}")
    say(f"  decisive forks: {len(dec)} on {len(tasks)} tasks: {tasks}")
    say(f"  depth: {dict(sorted(Counter(f.depth for _, f in dec).items()))}  at depth 0/1: {shallow}/{len(dec)}")
    for v, f in dec:
        say(f"  [{v}] {f.task}  p_adj={f.p_adj:.4f}  depth {f.depth}  spread {f.spread:.2f}\n      {describe_fork(f)}")
    out.setdefault("h2", {})[lvl] = {"forks_tested": n_forks, "decisive": len(dec), "tasks": tasks,
                                     "held": len(tasks) >= 3}
    out.setdefault("h3", {})[lvl] = {"shallow": shallow, "decisive": len(dec),
                                     "held": bool(dec) and shallow / len(dec) > 0.5}

# 4. temperature 0 vs the sampled majority
say("\n== 4. Temperature 0 (seed 0) vs 30-run majority, qwen3:8b/loop (need >= 10% differ)")
t0 = by(V["qwen3:8b/loop/t0"], lambda r: r.task)
samp = by(V["qwen3:8b/loop"], lambda r: r.task)
differ, ties, rows, unrepeat = [], [], [], []
for t in sorted(samp):
    k = sum(bool(r.passed) for r in samp[t])
    n = len(samp[t])
    g = {r.run: bool(r.passed) for r in t0[t]}
    paths = {r.run: tuple((s.tool, json.dumps(s.args, sort_keys=True)) for s in r.steps) + (r.end,) for r in t0[t]}
    if len(set(paths.values())) > 1 or len(set(g.values())) > 1:
        unrepeat.append((t, len(set(paths.values())), sorted(g.values())))
    if 2 * k == n:
        ties.append(t)
        continue
    maj = 2 * k > n
    if g["seed-0"] != maj:
        differ.append((t, g["seed-0"], k, n))
say(f"  differ: {len(differ)}/{len(samp)} = {len(differ)/len(samp):.3f}   ties excluded: {ties}")
for t, g0, k, n in differ:
    say(f"    {t:22} t0 {'PASS' if g0 else 'fail'}   sampled {k}/{n} pass")
say(f"  temperature-0 seeds 0-2 not identical (paths or verdicts): {len(unrepeat)}/{len(samp)} tasks")
for t, npaths, vs in unrepeat:
    say(f"    {t:22} {npaths} distinct paths, verdicts {vs}")
out["h4"] = {"differ": len(differ), "tasks": len(samp), "ties": ties, "rows": differ,
             "t0_unrepeatable": unrepeat, "held": len(differ) / len(samp) >= 0.10}

# 5. qwen vs llama
say("\n== 5. qwen3:8b/loop vs llama3.1:8b/loop (need CI excluding 0 and route > half of delta at tool)")
out["h5"] = {}
comps = {}
for lvl in ("tool", "args"):
    c = compare(V["qwen3:8b/loop"], V["llama3.1:8b/loop"], level=lvl, n_boot=2000, n_perm=2000)
    comps[lvl] = c
    share = c.route / c.delta if c.delta else float("nan")
    say(f"  {lvl:5} delta {c.delta:+.3f} [{c.delta_ci[0]:+.3f}, {c.delta_ci[1]:+.3f}] p={c.p:.4f}   "
        f"route {c.route:+.3f} [{c.route_ci[0]:+.3f}, {c.route_ci[1]:+.3f}]   "
        f"execution {c.execution:+.3f} [{c.execution_ci[0]:+.3f}, {c.execution_ci[1]:+.3f}]   route share {share:.2f}")
    sig = [s for s in c.shifts if s.p_adj < 0.05]
    say(f"        route shifts tested {len(c.shifts)}, Holm-significant {len(sig)}")
    out["h5"][lvl] = {"delta": c.delta, "ci": c.delta_ci, "p": c.p, "route": c.route, "route_ci": c.route_ci,
                      "execution": c.execution, "execution_ci": c.execution_ci, "route_share": share,
                      "shifts": len(c.shifts), "shifts_sig": len(sig)}
c = comps["tool"]
ci_ex0 = c.delta_ci[0] > 0 or c.delta_ci[1] < 0
out["h5"]["held"] = ci_ex0 and abs(c.route) > abs(c.delta) / 2 and (c.route * c.delta > 0)
say("  per task at tool (largest |delta| first):")
for row in sorted(c.per_task, key=lambda x: -abs(x["delta"]))[:10]:
    say(f"    {row['task']:22} {row['pass_a']:.2f} -> {row['pass_b']:.2f}  delta {row['delta']:+.2f}  "
        f"route {row['route']:+.2f}  exec {row['execution']:+.2f}  paths {row['paths_a']}->{row['paths_b']}")

# exploratory: loop vs grounded
say("\n== Exploratory: qwen3:8b/loop vs qwen3:8b/grounded")
for lvl in ("tool", "args"):
    c = compare(V["qwen3:8b/loop"], V["qwen3:8b/grounded"], level=lvl, n_boot=2000, n_perm=2000)
    say(f"  {lvl:5} delta {c.delta:+.3f} [{c.delta_ci[0]:+.3f}, {c.delta_ci[1]:+.3f}] p={c.p:.4f}   "
        f"route {c.route:+.3f}   execution {c.execution:+.3f}")
    out.setdefault("explore_grounded", {})[lvl] = {"delta": c.delta, "ci": c.delta_ci, "p": c.p,
                                                   "route": c.route, "execution": c.execution}

# 6. A/A calibration
say("\n== 6. A/A: 20 random halvings per sampled variant (need <= 2/20 for each test)")
out["h6"] = {}
for v in SAMPLED:
    pfire = sfire = 0
    for s in range(20):
        a, b = aa_split(V[v], seed=s)
        c = compare(a, b, level="tool", n_boot=200, n_perm=1000, seed=s)
        pfire += c.p < 0.05
        sfire += any(x.p_adj < 0.05 for x in c.shifts)
    say(f"  {v:22} pass-rate test fired {pfire}/20   Holm route shift fired {sfire}/20")
    out["h6"][v] = {"p_fired": pfire, "shift_fired": sfire, "held": pfire <= 2 and sfire <= 2}

# exploratory: the recorded world raises an error for any request it never recorded (live MBTA would
# answer, often with an empty list). Redo prediction 2 without runs that hit such a miss.
say("\n== Exploratory: prediction 2 without runs that asked the world for something it never recorded")
clean = [r for r in runs if r.variant in SAMPLED and not r.meta.get("world_misses")]
say(f"  runs kept {len(clean)} of {sum(len(V[v]) for v in SAMPLED)}")
out["explore_no_miss"] = {}
for lvl in ("args", "tool"):
    cm = variant_maps(clean, level=lvl)
    dec = [(v, f) for v in SAMPLED for m in cm[v] for f in m.forks if f.p_adj < 0.05]
    tasks = sorted({f.task for _, f in dec})
    say(f"  {lvl:5} decisive forks {len(dec)} on {len(tasks)} tasks {tasks}  depth {dict(Counter(f.depth for _, f in dec))}")
    out["explore_no_miss"][lvl] = {"decisive": len(dec), "tasks": tasks}

say("\n== Verdicts")
for h in ("h1", "h2", "h3"):
    say(f"  {h}: args {out[h]['args']['held']}  tool {out[h]['tool']['held']}")
say(f"  h4: {out['h4']['held']}")
say(f"  h5: {out['h5']['held']}")
say(f"  h6: {all(x['held'] for x in out['h6'].values())}  {[(v, x['held']) for v, x in out['h6'].items()]}")
(HERE / "results.json").write_text(json.dumps(out, indent=1, default=str))

# the HTML report, with the same scoring rule applied
from forkmap.report import write_report  # noqa: E402

write_report([r for r in runs if r.variant in SAMPLED], HERE.parent.parent / "reports" / "transit.html",
             compare_pair=("qwen3:8b/loop", "llama3.1:8b/loop"), compare_level="tool",
             title="Transit agent: 3,420 runs, 3 variants, 38 tasks")
