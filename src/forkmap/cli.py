"""forkmap: run an agent many times, see where its runs split, and which splits decide the outcome.

    forkmap map runs.jsonl [--level args] [--task dep-park]
    forkmap compare a.jsonl b.jsonl [--level tool]
    forkmap aa runs.jsonl [--splits 20]
    forkmap report runs.jsonl [more.jsonl ...] [--compare A B] -o report.html
    forkmap proxy --upstream https://api.anthropic.com --out runs.jsonl --variant v2
"""

from __future__ import annotations

import argparse
import sys

from . import stats
from .analysis import describe_fork, variant_maps
from .canon import LEVELS
from .compare import aa_split, compare
from .trace import load


def pct(x: float) -> str:
    return "  n/a" if x != x else f"{100 * x:4.0f}%"


def cmd_map(a) -> int:
    runs = load(a.runs)
    if a.task:
        runs = [r for r in runs if r.task in a.task]
    if not runs:
        print("no runs", file=sys.stderr)
        return 1
    for v, maps in variant_maps(runs, a.level, a.min_branch).items():
        n_runs = sum(m.tree.root.n for m in maps)
        decisive = [f for m in maps for f in m.forks if f.p_adj < a.alpha]
        print(f"\n{v}: {len(maps)} tasks, {n_runs} runs, level {a.level}")
        print(f"  {sum(m.n_paths > 1 for m in maps)} tasks took more than one path; "
              f"{sum(len(m.forks) for m in maps)} forks with {a.min_branch}+ runs per branch; "
              f"{len(decisive)} decide the outcome (Holm p < {a.alpha})\n")
        print(f"  {'task':26} {'runs':>4} {'pass':>5}  95% CI       {'paths':>5} {'top':>5}")
        for m in maps:
            lo, hi = m.ci
            print(f"  {m.tree.task:26} {m.tree.root.n:4} {pct(m.rate)}  [{pct(lo)},{pct(hi)}]"
                  f" {m.n_paths:5} {pct(m.top_share)}")
        for f in sorted(decisive, key=lambda f: f.p_adj):
            print(f"\n  decisive fork in {f.task} (p = {f.p_adj:.2g}) {describe_fork(f)}")
    return 0


def cmd_compare(a) -> int:
    ra, rb = load(a.a), load(a.b)
    c = compare(ra, rb, a.level, a.min_branch, seed=a.seed)
    print(f"\n{c.b} vs {c.a} on {len(c.tasks)} shared tasks (level {c.level})")
    print(f"  pass rate change   {100 * c.delta:+.1f} pts  [{100 * c.delta_ci[0]:+.1f}, {100 * c.delta_ci[1]:+.1f}]"
          f"  permutation p = {c.p:.3g}")
    print(f"    route term       {100 * c.route:+.1f} pts  [{100 * c.route_ci[0]:+.1f}, {100 * c.route_ci[1]:+.1f}]"
          "  (runs went down different paths)")
    print(f"    execution term   {100 * c.execution:+.1f} pts  [{100 * c.execution_ci[0]:+.1f}, "
          f"{100 * c.execution_ci[1]:+.1f}]  (same paths, different results)")
    moved = sorted([s for s in c.shifts if s.p_adj < a.alpha], key=lambda s: s.p_adj)
    print(f"\n  {len(moved)} of {len(c.shifts)} shared nodes split differently (Holm p < {a.alpha})")
    for s in moved[: a.top]:
        where = "first step" if not s.prefix else "after " + " → ".join(s.prefix)
        keys = sorted(set(s.share_a) | set(s.share_b), key=lambda k: (-(s.share_a.get(k, 0) + s.share_b.get(k, 0)), k))
        print(f"\n  {s.task}, {where} (p = {s.p_adj:.2g})")
        for k in keys:
            print(f"      {k[:60]:60} {pct(s.share_a.get(k, 0))} → {pct(s.share_b.get(k, 0))}")
    print(f"\n  {'task':26} {c.a[:12]:>12} {c.b[:12]:>12}   route  exec")
    for t in sorted(c.per_task, key=lambda t: t["delta"]):
        print(f"  {t['task']:26} {pct(t['pass_a']):>12} {pct(t['pass_b']):>12}  {100 * t['route']:+5.0f} "
              f"{100 * t['execution']:+5.0f}")
    return 0


def cmd_aa(a) -> int:
    runs = load(a.runs)
    for v, vr in sorted(stats.by(runs, lambda r: r.variant).items()):
        fired_delta = fired_shift = 0
        for s in range(a.splits):
            x, y = aa_split(vr, seed=s)
            c = compare(x, y, a.level, a.min_branch, n_boot=200, seed=s)
            fired_delta += c.p < a.alpha
            fired_shift += any(sh.p_adj < a.alpha for sh in c.shifts)
        print(f"{v}: over {a.splits} A/A splits, pass-rate test fired {fired_delta}, route shifts fired {fired_shift}")
    return 0


def cmd_report(a) -> int:
    from .report import write_report
    runs = load(a.runs)
    path = write_report(runs, a.out, level=a.level, min_branch=a.min_branch, alpha=a.alpha,
                        compare_pair=a.compare, compare_level=a.compare_level, title=a.title)
    print(path)
    return 0


def cmd_proxy(a) -> int:
    from .proxy import serve
    serve(a.upstream, a.out, a.variant, a.host, a.port, a.idle)
    return 0


def main(argv=None) -> int:
    from . import __version__
    ap = argparse.ArgumentParser(prog="forkmap", description=__doc__.splitlines()[0])
    ap.add_argument("--version", action="version", version=f"forkmap {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, level="args"):
        p.add_argument("--level", choices=LEVELS, default=level)
        p.add_argument("--min-branch", type=int, default=3)
        p.add_argument("--alpha", type=float, default=0.05)

    p = sub.add_parser("map", help="where one variant's runs split, per task")
    p.add_argument("runs", nargs="+")
    p.add_argument("--task", nargs="*")
    common(p)
    p.set_defaults(fn=cmd_map)

    p = sub.add_parser("compare", help="did B change the pass rate, and through routes or execution?")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    common(p, "tool")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("aa", help="A/A check: how often the tests fire on two halves of the same runs")
    p.add_argument("runs", nargs="+")
    p.add_argument("--splits", type=int, default=20)
    common(p, "tool")
    p.set_defaults(fn=cmd_aa)

    p = sub.add_parser("report", help="write a self-contained HTML report")
    p.add_argument("runs", nargs="+")
    p.add_argument("-o", "--out", default="forkmap-report.html")
    p.add_argument("--compare", nargs=2, metavar=("A", "B"), help="two variant names to compare")
    p.add_argument("--compare-level", choices=LEVELS, default="tool")
    p.add_argument("--title", default="forkmap")
    common(p)
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("proxy", help="record any agent's tool calls by proxying its model API")
    p.add_argument("--upstream", required=True, help="e.g. https://api.anthropic.com or http://127.0.0.1:11434")
    p.add_argument("--out", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--idle", type=float, default=20.0, help="seconds after an answer before a run is closed")
    p.set_defaults(fn=cmd_proxy)

    a = ap.parse_args(argv)
    return a.fn(a)
