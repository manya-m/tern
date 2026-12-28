# Hypothesis: an empty model reply was treated as a finished answer

## Evidence

All 8 failed runs are listed in `/work/failures/INDEX.md`. Grepping the transcripts for
`assistant` messages with no `content` and no `tool_calls` shows that "empty replies"
(usually with `finish_reason == "length"`, i.e. the whole output budget spent on hidden
reasoning, or with no content emitted at all) happened in 6 of the 8 failures:

| transcript | empty assistant messages | what the agent did next |
|---|---|---|
| `phase6a-review80-b__freight-dispatch-shift` | 22, 24, 26, 28, 30 | msgs 23–27 are `TRUNCATED_NOTE`; after 4 empties in a row (msg 28) the loop fell into the finish gate → reviewer note (msg 29) → empty reply 30 → run ended `status: done` with `/workspace/dispatch` never created. `tern.log` shows four consecutive completions of exactly 16,000 tokens. |
| `phase6a-review80__freight-dispatch-shift` | 25, 29, 31, 33, 35, 37 | same pattern: four 16,000-token completions, then the finish gate fired on an empty claim and the run ended `done` with no deliverable. |
| `phase6a-review80-b__formal-crypto` | 204, 212, 351, 397 (→ `TRUNCATED_NOTE`), 299 (→ **reviewer note**) | msg 299 was empty yet opened the review gate; msg 204/212/351/397 each burned a 16,000-token completion. |
| `phase6a-review80-b__vllm-deepseek-streaming` | 159 (→ **reviewer note**), 495 (→ `TRUNCATED_NOTE`) | msg 159 was empty yet opened the review gate; the reviewer found the bug unfixed. |
| `phase6a-review80__vllm-deepseek-streaming` | 500, 656, 785 | each became a `TRUNCATED_NOTE`. |
| `phase6a-review80__legacy-utility-triage` | 329 | became a `TRUNCATED_NOTE`. |

Code cause (`tern/agent.py`, before the change):

```python
truncated = completion.finish_reason == "length"
truncated_in_a_row = truncated_in_a_row + 1 if truncated else 0
if not completion.tool_calls and not (truncated and truncated_in_a_row <= MAX_TRUNCATED_IN_A_ROW):
    if gate_open:
        final = completion.content
        break
    gate_open = self.gate_fired = True
    ... reviewer ...
```

An empty completion (no text, no tool calls) satisfies `not completion.tool_calls`, and once
the truncation allowance is used up (or `finish_reason` is not `length`) the loop treats it as
a normal "I'm done" answer. So the model can skip the finish gate / review gate on an empty
claim, and when the gate is already open (or off) the run terminates `status: done` with
`final_text == ""`. The prompt for the reviewer even receives `"(no claim given)"` and the
transcript shows the reviewer then reporting that the required output does not exist. This is
a general loop bug, independent of task subject: any run where the provider returns a
reasoning-only or otherwise empty completion can silently terminate as "done" with no work
done, or waste a reviewer sub-agent on an empty claim.

Related but distinct observation (not addressed here): `layout-config-recreation` runs hit
the `budget` cap after 798/1179 turns — those are long-horizon exploration/verification
issues, not empty replies, and none of their transcripts contain empty assistant messages.

## Change

In `/work/src/tern/agent.py`:

- Added `MAX_EMPTY_REPLIES = 3` and `EMPTY_REPLY_NOTE`, a short user message telling the
  model its reply was empty (no text, no tool call) and was not treated as an answer, and to
  continue by calling a tool or writing a short reply.
- In `Agent.run`, track `empty_in_a_row` (reset on any non-empty reply).
  - If `empty_in_a_row > MAX_EMPTY_REPLIES`, stop with `status="error"` and
    `error="model returned N empty replies in a row"` instead of silently finishing.
  - Otherwise skip the finish-gate/`break` branch for an empty completion and append
    `EMPTY_REPLY_NOTE` (or `TRUNCATED_NOTE` if it was also truncated) as the next user turn,
    so the agent keeps working.
  - Non-empty behaviour (including `test_repeated_truncation_eventually_stops`) is unchanged.

Tests added in `tests/test_agent.py`:

- `test_empty_reply_is_not_treated_as_done` — empty then a real reply → `done`, `turns == 2`,
  the follow-up request carries an "empty" note.
- `test_repeated_empty_replies_eventually_error` — 6 empty replies → `status == "error"`,
  `turns == 4`, error mentions "empty replies".
- `test_empty_reply_does_not_fire_finish_gate` — with `finish_gate=True`, empty → "Done" →
  "Verified": the gate fires only after "Done", final text is "Verified".

Full offline suite: `cd /work/src && python -m pytest -q` → **108 passed**.

## Expected improvement

- Runs that hit an empty (reasoning-only or length-exhausted) completion no longer end as
  `done` with an empty answer and no deliverable; they get a nudge to act instead.
- The review/finish gate is no longer opened by an empty claim, so reviewers are not spent
  checking what is effectively "no claim given".
- Pathological loops of empty replies terminate with a clear error rather than pretending
  success.

## Uncertainty

- The root cause of the empty completions is the provider/model (long hidden reasoning
  hitting `max_output_tokens`), which this code change does not remove; it only prevents the
  agent loop from misinterpreting them as completion. Some of these runs (e.g.
  freight-dispatch-shift) also spent five consecutive full-length completions without any
  progress, so the task may still fail if the model cannot produce a usable reply quickly —
  but it will no longer be silently marked `done` after no work.
- The `layout-config-recreation` and some `vllm-deepseek-streaming` failures are budget / long
  exploration issues unlikely to be fixed by this change.
