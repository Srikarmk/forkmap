"""A self-contained HTML report: one path map per task, and the comparison if two variants are named.

A path map reads left to right, one column per step. Each box is a node of the tree; its height is the share
of runs that reached it and its colour is their pass rate, from orange (none passed) through grey to blue
(all passed). A fork whose branches pass at different rates (Holm p < alpha) has its branches outlined.
"""

from __future__ import annotations

import html
import math
import re
from datetime import date
from pathlib import Path

from .analysis import TaskMap, short, variant_maps
from .canon import is_end
from .compare import compare
from .trace import Run

FAIL, MID, PASS, NONE = (224, 83, 31), (201, 196, 184), (31, 69, 255), "#dcd7cc"
INK, MUTED, BONE, CARD = "#141414", "#55524b", "#f1eee7", "#e8e4db"


def colour(rate: float) -> str:
    if rate != rate:
        return NONE
    a, b, t = (FAIL, MID, rate * 2) if rate < 0.5 else (MID, PASS, rate * 2 - 1)
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.0f}%"


_ARG = re.compile(r",\s(?=[A-Za-z_][\w-]*=)")


def box_label(tok: str, siblings: list[str], parent: str | None) -> str:
    """What a box says. Next to a box calling the same tool, the tool name tells you nothing, so show the
    argument values that tell the branches apart; the full step is in the tooltip."""
    if is_end(tok) or "(" not in tok or not tok.endswith(")"):
        return tok
    name, inner = tok[:-1].split("(", 1)
    same = [t for t in siblings if t != tok and t.startswith(name + "(")]
    if not same and not (parent or "").startswith(name + "("):
        return tok
    vals = [a.split("=", 1)[1] if "=" in a else a for a in _ARG.split(inner)] if inner else []
    return " · ".join(v for v in vals if v) or name + "()"


def icicle(m: TaskMap, alpha: float, width: int = 1040, height: int = 260) -> str:
    tree = m.tree
    total = tree.root.n
    depth = max((len(p) for p, _ in tree.paths()), default=1)
    colw = (width - 2) / max(depth, 1)
    decisive = {f.prefix for f in m.forks if f.p_adj < alpha}
    rects = []

    def place(node, prefix, y0):
        y = y0
        sibs = list(node.children)
        for tok, ch in sorted(node.children.items(), key=lambda kv: (-kv[1].n, kv[0])):
            h = ch.n / total * height
            x = ch.depth * colw
            passes, graded = tree.passed(ch.runs)
            rate = passes / graded if graded else float("nan")
            outline = prefix in decisive
            tip = f"{tok}\n{ch.n} runs ({pct(ch.n / total)}), {passes}/{graded} pass"
            rects.append(
                f'<g><title>{esc(tip)}</title><rect x="{x + 1:.1f}" y="{y + 0.5:.1f}" width="{colw - 2:.1f}" '
                f'height="{max(h - 1, 0.8):.1f}" rx="2" fill="{colour(rate)}"'
                + (f' stroke="{INK}" stroke-width="2"' if outline else "") + "/>")
            if h >= 15:
                chars = int((colw - 12) / 6.6)
                label = short(box_label(tok, sibs, prefix[-1] if prefix else None), max(chars, 4))
                fg = "#fff" if rate == rate and (rate > 0.75 or rate < 0.2) else INK
                weight = ' font-weight="600"' if is_end(tok) else ""
                rects.append(f'<text x="{x + 7:.1f}" y="{y + min(h / 2, 14) + 4:.1f}" fill="{fg}" '
                             f'font-size="11.5"{weight}>{esc(label)}</text>')
                if h >= 38:
                    rects.append(f'<text x="{x + 7:.1f}" y="{y + min(h / 2, 14) + 18:.1f}" fill="{fg}" '
                                 f'font-size="10.5" opacity="0.85">{ch.n} runs · {pct(rate)} pass</text>')
            place(ch, prefix + (tok,), y)
            y += h

    place(tree.root, (), 0)
    return (f'<svg viewBox="0 0 {depth * colw:.0f} {height}" width="100%" role="img" '
            f'aria-label="path map for {esc(tree.task)}" font-family="inherit">' + "".join(rects) + "</svg>")


def fork_list(m: TaskMap, alpha: float) -> str:
    rows = []
    for f in sorted(m.forks, key=lambda f: f.p_adj):
        where = "First step" if not f.prefix else "After " + " → ".join(esc(short(t, 48)) for t in f.prefix)
        tag = f'<span class="dec">decides the outcome, p = {f.p_adj:.2g}</span>' if f.p_adj < alpha else \
            f'<span class="nd">p = {f.p_adj:.2g}</span>'
        bs = "".join(f"<li><code>{esc(short(b.token, 90))}</code> {b.n} runs, {b.passes}/{b.graded} pass "
                     f'<i style="background:{colour(b.rate)}"></i></li>' for b in f.branches)
        rows.append(f"<div class='fork'><p>{where} {tag}</p><ul>{bs}</ul></div>")
    return "".join(rows)


CSS = f"""
*{{box-sizing:border-box}}body{{margin:0;background:{BONE};color:{INK};font:15px/1.55 -apple-system,
BlinkMacSystemFont,"Inter","Segoe UI",Roboto,sans-serif}}main{{max-width:1120px;margin:0 auto;padding:56px 32px 96px}}
h1{{font-size:44px;line-height:1.05;letter-spacing:-.025em;margin:0 0 10px;font-weight:700}}
h2{{font-size:26px;letter-spacing:-.015em;margin:64px 0 14px;font-weight:700}}
h3{{font-size:19px;margin:0;font-weight:650;letter-spacing:-.01em}}.sub{{color:{MUTED};margin:0 0 28px;max-width:760px}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:7px 10px;
border-bottom:1px solid #d6d1c6}}th{{font-weight:600;color:{MUTED};font-size:13px}}td.n,th.n{{text-align:right}}
.task{{background:#faf8f4;border-radius:10px;padding:22px 24px;margin:18px 0}}.task header{{display:flex;
justify-content:space-between;align-items:baseline;gap:16px;margin-bottom:14px}}.meta{{color:{MUTED};font-size:13.5px}}
.fork{{margin-top:12px}}.fork p{{margin:0 0 4px;font-size:14px}}.fork ul{{margin:0;padding-left:18px;font-size:13.5px}}
.fork i{{display:inline-block;width:10px;height:10px;border-radius:2px;vertical-align:middle;margin-left:4px}}
code{{font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace}}.dec{{color:#1f45ff;font-weight:600;margin-left:6px}}
.nd{{color:{MUTED};margin-left:6px}}.big{{font-size:56px;font-weight:700;letter-spacing:-.03em;line-height:1}}
.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}}.cell{{background:#faf8f4;border-radius:10px;
padding:20px}}.cell .lbl{{color:{MUTED};font-size:13px}}.cell .v{{font-size:30px;font-weight:700;letter-spacing:-.02em}}
.legend{{display:flex;align-items:center;gap:8px;color:{MUTED};font-size:12.5px;margin:4px 0 0}}.legend b{{display:inline-block;
width:160px;height:10px;border-radius:2px;background:linear-gradient(90deg,{colour(0)},{colour(.5)},{colour(1)})}}
details summary{{cursor:pointer;color:{MUTED};font-size:14px;margin:8px 0}}
"""


def write_report(runs: list[Run], out: str | Path, level: str = "args", min_branch: int = 3, alpha: float = 0.05,
                 compare_pair: list[str] | None = None, compare_level: str = "tool", title: str = "forkmap") -> Path:
    maps = variant_maps(runs, level, min_branch)
    body = [f"<h1>{esc(title)}</h1><p class='sub'>{len(runs)} runs, {len({r.task for r in runs})} tasks, "
            f"{len(maps)} variant{'s' if len(maps) != 1 else ''}. Paths compared at the “{level}” level. "
            f"Generated {date.today().isoformat()}.</p>"]

    body.append("<table><tr><th>Variant</th><th class=n>Runs</th><th class=n>Pass rate</th>"
                "<th class=n>Tasks with 2+ paths</th><th class=n>Forks tested</th><th class=n>Decisive forks</th></tr>")
    for v, ms in maps.items():
        n = sum(m.tree.root.n for m in ms)
        g = sum(m.graded for m in ms)
        rate = sum(m.rate for m in ms if m.graded) / max(1, sum(1 for m in ms if m.graded))
        body.append(f"<tr><td>{esc(v)}</td><td class=n>{n}</td><td class=n>{pct(rate) if g else 'n/a'}</td>"
                    f"<td class=n>{sum(m.n_paths > 1 for m in ms)} of {len(ms)}</td>"
                    f"<td class=n>{sum(len(m.forks) for m in ms)}</td>"
                    f"<td class=n>{sum(f.p_adj < alpha for m in ms for f in m.forks)}</td></tr>")
    body.append("</table>")

    if compare_pair:
        a, b = compare_pair
        ra, rb = [r for r in runs if r.variant == a], [r for r in runs if r.variant == b]
        c = compare(ra, rb, compare_level, min_branch)
        pts = lambda x: f"{100 * x:+.1f}"  # noqa: E731
        ci = lambda lo, hi: f"[{pts(lo)}, {pts(hi)}]"  # noqa: E731
        body.append(f"<h2>{esc(b)} vs {esc(a)}</h2><p class='sub'>Pass rate change, averaged over {len(c.tasks)} "
                    f"shared tasks, split into what changed the route and what changed the result on the same "
                    f"route (paths at the “{compare_level}” level). Intervals are 95% bootstrap.</p>"
                    f"<div class='grid'><div class='cell'><div class='lbl'>Pass rate change (points)</div>"
                    f"<div class='v'>{pts(c.delta)}</div><div class='meta'>{ci(*c.delta_ci)}, p = {c.p:.2g}</div></div>"
                    f"<div class='cell'><div class='lbl'>Route term</div><div class='v'>{pts(c.route)}</div>"
                    f"<div class='meta'>{ci(*c.route_ci)}</div></div><div class='cell'><div class='lbl'>"
                    f"Execution term</div><div class='v'>{pts(c.execution)}</div><div class='meta'>"
                    f"{ci(*c.execution_ci)}</div></div></div>")
        moved = sorted([s for s in c.shifts if s.p_adj < alpha], key=lambda s: s.p_adj)
        if moved:
            body.append(f"<h3 style='margin-top:28px'>Where the routes moved ({len(moved)} of {len(c.shifts)} "
                        "shared nodes)</h3><table><tr><th>Task</th><th>Node</th><th>Branch</th>"
                        f"<th class=n>{esc(a)}</th><th class=n>{esc(b)}</th></tr>")
            for s in moved[:20]:
                keys = sorted(set(s.share_a) | set(s.share_b), key=lambda k: (-(s.share_a.get(k, 0) + s.share_b.get(k, 0)), k))
                where = "first step" if not s.prefix else "after " + " → ".join(short(t, 30) for t in s.prefix)
                for i, k in enumerate(keys):
                    body.append(f"<tr><td>{esc(s.task) if i == 0 else ''}</td><td>{esc(where) if i == 0 else ''}"
                                f"</td><td><code>{esc(short(k, 60))}</code></td><td class=n>{pct(s.share_a.get(k, 0))}"
                                f"</td><td class=n>{pct(s.share_b.get(k, 0))}</td></tr>")
            body.append("</table>")

    for v, ms in maps.items():
        body.append(f"<h2>{esc(v)}</h2><p class='legend'>Pass rate <span>0%</span><b></b><span>100%</span> · box "
                    "height = share of runs · outlined = branches of a fork that decides the outcome</p>")
        order = sorted(ms, key=lambda m: (-sum(f.p_adj < alpha for f in m.forks), -m.n_paths, m.tree.task))
        for m in order:
            lo, hi = m.ci
            meta = (f"{m.tree.root.n} runs · {pct(m.rate)} pass [{pct(lo)}, {pct(hi)}] · {m.n_paths} "
                    f"path{'s' if m.n_paths != 1 else ''}")
            forks_html = fork_list(m, alpha)
            body.append(f"<section class='task'><header><h3>{esc(m.tree.task)}</h3><span class='meta'>{meta}"
                        f"</span></header>{icicle(m, alpha)}"
                        + (f"<details{' open' if any(f.p_adj < alpha for f in m.forks) else ''}><summary>"
                           f"{len(m.forks)} fork{'s' if len(m.forks) != 1 else ''} tested</summary>{forks_html}"
                           "</details>" if m.forks else "") + "</section>")

    out = Path(out)
    out.write_text(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
                   f"content='width=device-width,initial-scale=1'><title>{esc(title)}</title><style>{CSS}</style>"
                   f"</head><body><main>{''.join(body)}</main></body></html>")
    return out
