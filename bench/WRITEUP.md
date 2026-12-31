# Draft write-up: building a cheap terminal agent, and what the measurements said

*Draft for review. All numbers come from files in `bench/results/` and `bench/selfimprove/log.jsonl`.*

I built **tern**, a terminal coding agent in about 2,650 lines of Python, to see how far a small,
cheap model could get on Terminal-Bench 4.1 tasks, and to measure every change instead of
guessing.

**The baseline was cheap and decent.** v0 is a plain loop: stream a reply, run the tool calls,
feed results back, with prompt caching (97% of input tokens served from cache), a finish gate,
loop detection and hard spend limits. On a 30-task subset of Terminal-Bench 4.1 it passed
**6/30 (20%) for $4.50 total, $0.15 per task**.

**Then I added the features everyone talks about.** Sub-agents (a `task` tool that starts a
fresh agent), a Recursive Language Model tool (`rlm_query`: the model searches a huge output
with code instead of reading a truncated copy), and an automatic reviewer sub-agent that checks
the work the first time the agent says "done".

- On its own benchmark, **RLM worked**: on questions about a 5.2M-character log it answered
  5/5 for $0.0014, against 1/5 for $0.077 when the log was truncated to fit.
- But **the model never chose to use it**, or sub-agents, in the final run: 0 calls each.
- The **reviewer** moved the practice score from 0/10 to 2/10 at a lower cost per trial, so it
  became the v1 default.

**The final test said otherwise.** v1 passed **3/30 for $5.60** against v0's 6/30. The reviewer's
approval was a real signal (3 of the 12 runs it approved passed, none of the 17 it flagged), but
the main agent could not act on its findings. With 5 practice tasks, a two-pass gain was noise,
and I chose a default on it.

**Self-improvement found real bugs, not wins.** Twice, tern read its own failed runs in a sealed,
offline container and proposed one change to its own code (about $0.12 per proposal). Both changes
were genuine, general bug fixes: an empty reply was counted as "done", and images were removed
from context before the model saw them. Both passed every test, and both were rejected because
neither raised the practice score.

**Then I cut what the data said was unused.** Across 61 benchmark trials and about 17,700 tool
calls, 70% were `bash`; `grep`, `find_files`, a todo list and a tmux terminal were used a handful
of times or never. I removed them, and made sub-agents, RLM and the reviewer opt-in flags, so the
default agent is the lean setup that scored best.

**What I would do differently:** a larger practice set before choosing defaults, and making the
reviewer's findings a concrete to-do list the agent must close, not advice it can ignore.

## Resume bullets (draft)

- Built **tern**, a terminal coding agent in Python (~2,650 lines, 127 offline tests) with
  streaming tool use, opt-in sub-agents and a Recursive Language Model tool, and hard spend
  limits; 97% prompt-cache hit rate. Cut its tool set from 9 to 5 after measuring ~17,700 tool
  calls (70% were `bash`).
- Benchmarked it on a 30-task subset of Terminal-Bench 4.1 (self-reported): **6/30 at $0.15 per
  task**; ran controlled ablations and reported that a reviewer sub-agent that helped on practice
  tasks lowered the final score (3/30).
- Designed a sandboxed self-improvement loop in which the agent diagnoses its own failed runs and
  patches its own code; it found 2 real bugs for about $0.12 each, judged by a keep-or-reject
  rule fixed in advance.
