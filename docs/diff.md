# Comparing two runs: `crashlab diff`

`crashlab diff A B` compares two recorded runs step by step, for example a failing run
and a fixed fork, or a recording and its replay. `B` can be left out when `A` is a fork
or replay: it is then compared with its parent.

## Two alignments

| `--align` | How steps are paired | Best for |
|---|---|---|
| `index` (default) | Step *i* of A with step *i* of B | Runs with the same shape, where you want the checks, findings and usage tables too |
| `lcs` | Longest common subsequence of step kind and name (`difflib.SequenceMatcher`) | Runs where a step was inserted or removed, so later steps shift |

With `--align index`, one extra tool call near the start makes every later step look
different. `--align lcs` reports that call as *added* (only in B) or *removed* (only in A)
and keeps the steps after it matched. Chat steps are matched by kind only, so swapping the
model shows up as a changed step (`model`) instead of a removed step plus an added one.

## LCS-aligned diff

```bash
crashlab diff RUN_A RUN_B --align lcs          # terminal view
crashlab diff RUN_A RUN_B --align lcs --full   # details for every differing step
crashlab diff RUN_A RUN_B --align lcs --json   # machine-readable result
crashlab diff RUN_A RUN_B --align lcs --html diff.html
```

The terminal view shows:

- a header with each run's name, status, outcome, error and step count, marking what changed;
- the aligned steps, with the step index in A and in B and one of `same`, `changed (...)`,
  `+ added in B`, `- removed from A`;
- the first divergence, with a compact text diff (truncated when long) of what changed:
  tool arguments (`args`), tool results (`result`), model output (`output`), the request
  of an LLM call (`request`), or the step error (`error`);
- a summary line with the counts of same, changed, added and removed steps.

`--full` prints the details of every differing step, not only the first.

## Python API

```python
import crashlab

d = crashlab.diff_runs("RUN_A", "RUN_B")   # run ids, prefixes, "last" or Run objects
print(d.summary())
fd = d.first_divergence                   # an AlignedStep, or None
print(d.counts)                           # same / changed / added / removed / a_steps / b_steps
for row in d.steps:
    print(row.a_idx, row.b_idx, row.kind, row.changes)
data = d.to_dict()                        # same shape as --json
```

`crashlab.diff_runs` returns a `crashlab.AlignedRunDiff`. Each `AlignedStep` has `kind`
(`same`, `changed`, `added`, `removed`), `a` / `b` (the steps, `None` when missing),
`a_idx` / `b_idx`, `changes` and `diffs` (change name to text diff). `run_changes` holds
the status, outcome, error and output of both runs and whether each changed.

`--json` prints `to_dict()`:

```json
{
  "a": "...", "b": "...", "alignment": "lcs", "identical": false,
  "first_divergence": {"position": 1, "kind": "added", "a_idx": null, "b_idx": 1, "...": "..."},
  "counts": {"same": 1, "changed": 1, "added": 1, "removed": 1, "a_steps": 3, "b_steps": 3},
  "run": {"status": ["ok", "error"], "status_changed": true, "...": "..."},
  "summary": "first divergence at B step 1: ...",
  "steps": [{"kind": "same", "a_idx": 0, "b_idx": 0, "operation": "chat", "...": "..."}]
}
```

## Notes

- Response ids, tool-call ids, usage and similar values that differ between any two live
  calls are ignored, as in `crashlab diff` with the default alignment.
- Whether a step was served from a cassette (`source`) is not counted as a change, so a
  recording and its strict replay compare as the same when the calls match.
- `--markdown` and `--fail-on-regression` keep their index-aligned meaning;
  `--fail-on-regression` uses the same regression rules with either alignment.
- The existing `crashlab.diff(a, b)` (index alignment) is unchanged.
