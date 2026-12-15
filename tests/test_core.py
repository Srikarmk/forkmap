import math

import pytest

from forkmap import stats
from forkmap.canon import path, token
from forkmap.compare import _decompose, aa_split, compare
from forkmap.sim import simulate
from forkmap.trace import Run, Step, load, save
from forkmap.tree import adjust, build, forks


def test_fisher_known_values():
    # R: fisher.test(matrix(c(3,1,1,3),2))$p.value == 0.4857143
    assert stats.fisher_2x2(3, 1, 1, 3) == pytest.approx(0.4857143, abs=1e-6)
    # R: fisher.test(matrix(c(10,0,0,10),2))$p.value == 1.082509e-05
    assert stats.fisher_2x2(10, 0, 0, 10) == pytest.approx(1.082509e-05, rel=1e-5)
    assert stats.fisher_2x2(0, 0, 5, 5) == 1.0


def test_wilson_edges():
    lo, hi = stats.wilson(0, 10)
    assert lo == 0 and hi == pytest.approx(0.2775, abs=1e-3)
    assert math.isnan(stats.wilson(0, 0)[0])


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_token_levels_normalize():
    s1, s2 = Step("dep", {"stop": "Park  Street", "route": None}), Step("dep", {"stop": "park street"})
    assert token(s1, "args") == token(s2, "args") == "dep(stop=park street)"
    assert token(Step("dep", {"b": 1, "a": 2}), "keys") == "dep(a, b)"
    assert token(s1, "tool") == "dep"


def test_roundtrip(tmp_path):
    r = Run("t", "v", [Step("a", {"x": 1})], end="limit", passed=False, run="1", meta={"seconds": 2})
    save([r], tmp_path / "r.jsonl")
    (back,) = load(tmp_path / "r.jsonl")
    assert back.to_json() == r.to_json()
    with pytest.raises(ValueError):
        Run("t", "v", [], end="crashed")


def test_tree_counts_and_paths():
    runs = [Run("t", "v", [Step("a"), Step("b")], passed=True), Run("t", "v", [Step("a")], passed=False),
            Run("t", "v", [Step("c")], end="error", passed=False)]
    tr = build(runs, "tool")
    assert tr.root.n == 3 and tr.root.children["a"].n == 2
    assert path(runs[2], "tool") == ("c", "■ error")
    assert sum(len(idx) for _, idx in tr.paths()) == 3


SPLIT = {"branches": {"good": (0.5, {"pass": 0.9}), "bad": (0.5, {"pass": 0.1})}}
FLAT = {"branches": {"good": (0.5, {"pass": 0.5}), "bad": (0.5, {"pass": 0.5})}}


def test_finds_a_decisive_fork():
    tr = build(simulate(SPLIT, 60, seed=1), "tool")
    (f,) = adjust(forks(tr))
    assert f.depth == 0 and f.p_adj < 0.001 and f.spread > 0.5


def test_decomposition_adds_up():
    a = [(("x",), True), (("x",), False), (("y",), False)]
    b = [(("x",), True), (("z",), True), (("z",), False), (("x",), True)]
    d, r, e = _decompose(a, b)
    assert d == pytest.approx(3 / 4 - 1 / 3)
    assert d == pytest.approx(r + e)


def test_route_vs_execution_attribution():
    a = simulate({"branches": {"good": (0.2, {"pass": 0.9}), "bad": (0.8, {"pass": 0.1})}}, 400, "t", "A", 1)
    b = simulate({"branches": {"good": (0.8, {"pass": 0.9}), "bad": (0.2, {"pass": 0.1})}}, 400, "t", "B", 2)
    c = compare(a, b, n_boot=300, n_perm=300)
    assert c.delta > 0.35 and c.route > 0.3 and abs(c.execution) < 0.08
    assert c.shifts and c.shifts[0].p_adj < 0.01


def test_aa_is_quiet():
    """Over 40 A/A splits of a forky agent, the delta test fires at about its 5% rate, not more."""
    spec = {"branches": {"a": (0.4, SPLIT), "b": (0.4, FLAT), "answer": (0.2, {"pass": 0.6})}}
    fired = 0
    for s in range(40):
        runs = []
        for t in range(6):
            runs += simulate(spec, 30, f"t{t}", "v", seed=100 * s + t)
        a, b = aa_split(runs, seed=s)
        fired += compare(a, b, n_boot=50, n_perm=200, seed=s).p < 0.05
    assert fired <= 6


def test_box_label_shows_the_arguments_that_tell_branches_apart():
    from forkmap.report import box_label
    a = "next_departures(route=red, green, orange, stop=central)"
    b = "next_departures(route=red, stop=central)"
    assert box_label(a, [a, b], None) == "red, green, orange · central"
    assert box_label(b, [b], a) == "red · central"           # same tool as the step before it
    assert box_label("find_nearby(place=fenway)", ["plan_trip(to=x)"], None) == "find_nearby(place=fenway)"
    assert box_label("■ answer", [], None) == "■ answer"
