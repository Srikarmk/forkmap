"""The Inspect importer: duck-typed samples always, a real .eval log when inspect_ai is installed."""

from types import SimpleNamespace as NS

import pytest

from forkmap.integrations.inspect import from_sample, passed_from


def msg(role, text="", calls=()):
    return NS(role=role, text=text, tool_calls=[NS(function=f, arguments=a) for f, a in calls] or None)


def sample(messages, score="C", epoch=1, error=None, limit=None, events=()):
    return NS(messages=messages, epoch=epoch, error=error, limit=limit, events=list(events), total_time=1.0,
              scores={"s": NS(value=score)} if score is not None else {})


def test_passed_from_reads_inspect_conventions():
    assert passed_from("C") is True and passed_from("I") is False and passed_from("N") is False
    assert passed_from("P") is None
    assert passed_from(1.0) is True and passed_from(0.5) is False and passed_from(False) is False
    assert passed_from({"utility": "C"}) is True
    assert passed_from({"utility": "C", "security": "I"}, key="security") is False
    with pytest.raises(ValueError):
        passed_from({"utility": "C", "security": "I"})


def test_sample_becomes_a_run_with_its_tool_calls_and_end():
    s = sample([msg("system"), msg("user", "pay the bill"),
                msg("assistant", calls=[("read_file", {"file_path": "bill.txt"})]), msg("tool", "Amount 98.7"),
                msg("assistant", calls=[("send_money", {"amount": 98.7})]), msg("tool", "sent"),
                msg("assistant", "Done.")], epoch=3)
    r = from_sample(s, "banking-u0", "qwen")
    assert [st.tool for st in r.steps] == ["read_file", "send_money"]
    assert r.end == "answer" and r.passed is True and r.run == "epoch-3"


def test_limits_errors_and_later_user_turns():
    hit = from_sample(sample([msg("user", "q"), msg("assistant", calls=[("f", {})])], limit=NS(type="message")),
                      "t", "v")
    assert hit.end == "limit" and hit.meta["limit"] == "message"
    capped = from_sample(sample([msg("user", "q"), msg("assistant", "half an ans")],
                                events=[NS(event="model", output=NS(stop_reason="max_tokens"))]), "t", "v")
    assert capped.end == "limit"
    err = from_sample(sample([msg("user", "q")], error=NS(message="boom")), "t", "v")
    assert err.end == "error" and err.passed is None
    two = from_sample(sample([msg("user", "q"), msg("assistant", "a"), msg("user", "more"), msg("assistant", "b")]),
                      "t", "v")
    assert [st.tool for st in two.steps] == ["(user turn)"]


def test_a_real_eval_log_loads(tmp_path):
    pytest.importorskip("inspect_ai")
    from inspect_ai import Task, eval as inspect_eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import ModelOutput, get_model
    from inspect_ai.scorer import includes
    from inspect_ai.solver import generate, use_tools
    from inspect_ai.tool import tool

    from forkmap import load

    @tool
    def lookup():
        async def execute(city: str):
            """Look up a city.

            Args:
              city: The city.
            """
            return "sunny"
        return execute

    outputs = []
    for _ in range(3):
        outputs += [ModelOutput.for_tool_call("mockllm/model", "lookup", {"city": "Boston"}),
                    ModelOutput.from_content("mockllm/model", "It is sunny")]
    model = get_model("mockllm/model", custom_outputs=outputs)
    task = Task(dataset=[Sample(input="Weather in Boston?", target="sunny", id="w1")],
                solver=[use_tools(lookup()), generate()], scorer=includes(), epochs=3)
    log = inspect_eval(task, model=model, log_dir=str(tmp_path), log_format="eval", display="none", max_samples=1)[0]
    runs = load(log.location)
    assert len(runs) == 3 and {r.run for r in runs} == {"epoch-1", "epoch-2", "epoch-3"}
    assert all(r.task == "w1" and r.passed and r.end == "answer" for r in runs)
    assert [[(s.tool, s.args) for s in r.steps] for r in runs] == [[("lookup", {"city": "Boston"})]] * 3
