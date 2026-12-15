# Transit agent: results

3,534 runs finished on 2026-12-15 (qwen3:8b loop, qwen3:8b grounded and llama3.1:8b loop at 30 seeds × 38
tasks; qwen3:8b loop at temperature 0 at 3 seeds). Predictions are in [HYPOTHESES.md](HYPOTHESES.md), written
before any full run. Every number below comes from `analyze.py`; its full output is in `results.txt` and
`results.json`, and the maps are in `reports/transit.html`.

**Two predictions held, one held partly, three failed.**

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 1 | ≥ 1/3 of tasks show 2+ paths (qwen loop, args) | 7 of 38 (18%); 6 of 38 at tool | failed |
| 2 | ≥ 3 tasks have a decisive fork | 12 forks on 8 tasks (args); 5 on 4 (tool) | held, with a caveat |
| 3 | most decisive forks at depth 0 or 1 | 12 of 12 (args); 5 of 5 (tool) | held |
| 4 | temperature 0 disagrees with the majority on ≥ 10% of tasks | 1 of 38 (3%) | failed |
| 5 | qwen and llama differ (CI excludes 0), and route is > half of it | −2.2 points [−11.1, +6.5], p = 0.06 | failed |
| 6 | A/A splits fire ≤ 2 of 20 | pass-rate test 0, 1, 0 of 20; route shift 1, 0, 0 of 20 | held |

## One scoring rule applied after the runs

The grounded agent retries when a reply is not grounded. On dep-back-bay, 6 of its runs hit the reply cap
on the first reply and then answered correctly on the retry. HYPOTHESES.md says any capped run counts as a
fail, so they are scored as fails. Counting them as passes changes no verdict.

## What the runs did

| Variant | Runs | Pass | Ended at the cap | Ended in an error |
|---|---|---|---|---|
| qwen3:8b loop | 1,140 | 88.9% | 21 | 0 |
| qwen3:8b grounded | 1,140 | 88.2% | 20 | 40 (LangGraph recursion limit) |
| llama3.1:8b loop | 1,140 | 86.8% | 0 | 0 |
| qwen3:8b loop, temperature 0 | 114 | 86.8% | 3 | 0 |

## 1. Paths multiply: failed

At qwen3:8b's shipped settings (temperature 0.6, top_p 0.95), 31 of 38 tasks took one path in all 30 runs.
The agent is far more repeatable than I expected. The grounded variant (21 of 38) and llama (17 of 38)
spread more, mostly because of the retry step and llama's habit of filling optional arguments differently.

## 2 and 3. Decisive forks, and where they sit: held

Every decisive fork sits at the first or second action. The clearest ones:

- **dep-central, qwen loop.** Asked for "the next train at Central", qwen sometimes passes every line in one
  `route` argument (`red, green, orange, ...`). The tool rejects it, and the agent usually repeats the call
  until the 8-call cap. Asking for `route=red` passed 5 of 5; the packed forms passed 2 of 25.
- **dep-kendall, qwen loop and grounded.** The same failure. In the loop agent, runs that asked for one
  route passed 12 of 12 and runs that packed several passed 5 of 18.
- **near-fenway, grounded.** After `find_nearby`, the runs that answered at once passed 4 of 18; the runs the
  grounding check sent back passed 11 of 12 (tool level).

**Caveat.** The recorded world raises an error for any request it never recorded. Live MBTA would answer
those, often with an empty list. About 7% of runs hit such a miss, and several decisive forks are built on
them: llama asking `plan_trip` for "logan airport" instead of "airport" (0 of 4 vs 23 of 25) fails only
because that query was never recorded. Without the runs that hit a miss, 4 decisive forks remain: on 2
tasks at args (dep-central, dep-kendall) and on 3 at tool (adding near-fenway). At tool the prediction
still holds without them; at args it does not.

## 4. Temperature 0: failed, for a reason worth knowing

Greedy decoding agreed with the 30-run majority on 36 of 37 tasks (near-fenway passed exactly 15 of 30, a tie, and is left
out). The one disagreement, dep-kendall, is a task the sampled agent passes 17 of 30 times. The three
temperature-0 seeds took the same path and got the same verdict on all 38 tasks. On this harness a single
greedy run is a fair summary of the majority, but it hides how often the agent fails: a task can pass at
temperature 0 and still fail 9 of 30 sampled runs (dep-park and plan-ruggles-central both do).

## 5. qwen vs llama: failed, but the split is the interesting part

llama3.1:8b scores 2.2 points below qwen3:8b, and the interval includes zero. The route/execution split
shows two effects pointing in opposite directions under that near-zero total:

| | Points | 95% interval |
|---|---|---|
| Total change (llama − qwen) | −2.2 | [−11.1, +6.5] |
| Route term (llama goes somewhere better) | +4.1 | [−0.3, +10.6] |
| Execution term (same path, worse answer) | −6.3 | [−14.0, −0.7] |

llama picks better first calls on the departure tasks (dep-back-bay +65 points of route, dep-central +71,
dep-kendall +43), because it never packs routes into one argument. On trip planning it takes exactly the same
single path as qwen and writes a worse answer from the same tool output: plan-north-copley 100% → 30%,
plan-govt-southst 100% → 40%, plan-park-fenway 100% → 63%. A pass-rate comparison alone would report "no
difference". 8 of the 16 shared decision points moved significantly after Holm correction.

## 6. Calibration: held

Over 20 random halvings of each variant's own runs, the pass-rate test fired once in 60 tries and a
Holm-corrected route shift appeared once in 60. Both are within the pre-registered bound of 2 of 20 per
variant.

## Exploratory

- **Grounding did nothing for the pass rate.** qwen loop vs grounded: −0.7 points [−3.3, +1.4], p = 0.46.
  It added 40 runs that looped into the recursion limit. On near-fenway the retry helped the runs it
  caught, but the task passed 15 of 30 in both variants.
- The prediction 2 check without world misses is above.

## Limits

- One harness, two 8B local models, 38 tasks. These results describe these agents, not agents in general.
- A fork is a natural experiment only when everything before it is the same. In this harness the recorded
  world returns the same tool output to the same request, so that holds. Against a live API it would hold
  only approximately.
- The decisive branch is the first point where the runs differ, not necessarily the cause. At dep-copley,
  qwen's `route=red` (8 of 8) and `route=orange` (0 of 16) both hit a world miss. What separated them was
  what the model did next: after the Red miss it tried the Green Line and found the suspension alert; after
  the Orange miss it repeated Orange and gave up.
