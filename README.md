# tern

A small, cheap terminal coding agent in Python, built to solve as many
[Terminal-Bench](https://www.tbench.ai) tasks as possible at the lowest cost, with every design
choice measured.

> **Result (self-reported, 30-task subset of Terminal-Bench 4.1):** **6/30 for $4.50**
> ($0.15 per task, 97% of input tokens from cache). Adding a reviewer sub-agent, sub-agents and
> RLM lifted the practice score but **lowered** the final one to 3/30, so they are opt-in.

- ~2,650 lines of Python, two runtime dependencies (`httpx`, `rich`), 127 offline tests
- Five tools: `bash`, `read_file`, `write_file`, `edit_file`, `view_image`
- Opt-in: sub-agents (`--subagents`), a Recursive Language Model tool (`--rlm`) and an
  independent reviewer (`--review`)
- Hard spend limits in code: per run, per sub-agent and a lifetime total

![tern fixing two bugs in a small project, then the tests pass](demo/demo.gif)

*Recorded with [vhs](https://github.com/charmbracelet/vhs) from `demo/demo.tape`: one real run.*

## Quick start

```bash
uv tool install git+https://github.com/manya-m/tern   # or, from a clone: uv tool install .
export OPENROUTER_API_KEY=...                          # any OpenAI-compatible API works
tern                                                   # interactive
tern -p "make the failing test pass" --yes --max-cost 0.50        # headless
tern -p "what does big.log say about disk errors?" --rlm --yes    # with RLM
```

Edits and commands ask for approval unless you pass `--yes`, in plain words rather than raw bash:

```
● Delete the old build folder and reinstall the project
    $ rm -rf build && pip install -e .
    ⚠ deletes files
    ⚠ installs software
  Allow this command?  y = yes · n = no · a = allow all commands this session ›
```

The model writes a one-sentence description for every command (`tern/approval.py` adds the
warnings), and file edits show a coloured diff. Interactive commands: `/plan`, `/undo`,
`/compact`, `/cost`, `/model`, `/clear`, `/resume`, `/help`.

## How it works

```mermaid
flowchart LR
    U[you / benchmark] --> A[agent loop<br/>agent.py]
    A <-->|streamed chat + tool calls| M[(model API<br/>llm.py)]
    A --> T[bash · read/write/edit_file · view_image]
    A -.->|--subagents| S[task: fresh copy of tern<br/>subagent.py]
    A -.->|--rlm| R[rlm_query: Python REPL<br/>over a huge file · rlm.py]
    A -.->|--review, first “done”| V[reviewer sub-agent]
    T & S & R --> E[Exec: local shell<br/>or docker exec]
    A --> B[budget: per run ·<br/>per sub-agent · total]
```

- **Agent loop** (`agent.py`): stream a reply, run its tool calls, feed the results back. The
  system prompt never changes and history is append-only, so ~97% of input tokens are served
  from the provider's cache. Long histories are compacted at 150k tokens.
- **Finish gate**: the first time the model says it is done, it must re-check the task's
  requirements once more. With `--review`, an independent reviewer sub-agent does the check
  instead and reports concrete problems.
- **Sub-agents** (`task`): a fresh agent with an empty history, the same system prompt and every
  tool but `task` (no recursion). It returns only its final text; its spending is capped and
  charged to the parent.
- **RLM** (`rlm_query`): instead of truncating a huge file, load it into a sandboxed Python REPL
  and let a model answer the question by running code over it, calling the model again on pieces.
- **Reliability**: continuation when a reply is cut off at the token limit, loop detection, a
  wrap-up warning at 80% of time or money, patient retries on network outages, image pruning.
- **Benchmark mode** (`tern/bench/`): a [Harbor](https://github.com/laude-institute/harbor)
  adapter. Commands run inside the task container via `docker exec`, and test and solution
  paths are blocked in code (`bench/guard.py`).

<!-- report:start -->
### Results (self-reported, 30-task subset of Terminal-Bench 4.1)

| run | tasks | passed | pass rate | total cost | cost / task | cache hit | wall time |
|---|---|---|---|---|---|---|---|
| final-v0 | 30 | 6 | 20.0% | $4.50 | $0.150 | 97% | 23.1 h |
| final-v1-a | 30 | 3 | 10.0% | $5.60 | $0.187 | 97% | 28.6 h |

Per-task results: [bench/report.md](bench/report.md).

### Ablations (practice tasks, not the final-test set)

| configuration | trials | passed | total cost | cost / trial |
|---|---|---|---|---|
| lean agent (reference) | 10 | 0 | $3.21 | $0.321 |
| + sub-agents, RLM, 30-step review gate | 5 | 0 | $1.55 | $0.309 |
| + sub-agents, RLM, 80-step review gate (v1) | 10 | 2 | $2.66 | $0.266 |

#### Review gate in final-v1-a

| reviewer verdict | trials | passed the hidden tests |
|---|---|---|
| approved | 12 | 3 |
| found problems | 17 | 0 |
| not reached | 1 | 0 |

Sub-agent (`task`) calls the model chose to make: 0; `rlm_query` calls: 0.

### RLM vs truncation on a huge output

Questions about one 5.2M-character log; truncation keeps the first 2.0M characters. Model deepseek/deepseek-v4.1-flash-1214 via stepfun/fp8.

| method | correct | cost |
|---|---|---|
| truncate and ask in one call | 1/5 | $0.0770 |
| rlm_query (code over the full log) | 5/5 | $0.0014 |

### Self-improvement rounds (practice tasks)

| round | tern's hypothesis | proposal cost | current | candidate | verdict |
|---|---|---|---|---|---|
| 1 | an empty model reply was treated as a finished answer | $0.125 | 2/10, $2.66 | 1/9, $2.92 | rejected: not better |
| 2 | freshly viewed images were pruned before the model saw them | $0.114 | 2/10, $2.66 | 1/9, $2.73 | rejected: not better |

### Tool usage

Tool calls across 61 benchmark trials (v1 final run and all practice runs).

| tool | calls | share | trials that used it |
|---|---|---|---|
| `bash` | 12,345 | 69.7% | 61/61 |
| `view_image` | 4,204 | 23.7% | 16/61 |
| `read_file` | 965 | 5.4% | 41/61 |
| `write_file` | 140 | 0.8% | 21/61 |
| `edit_file` | 45 | 0.3% | 7/61 |
| `todo_write` | 4 | 0.0% | 3/61 |
| `find_files` | 4 | 0.0% | 3/61 |
| `grep` | 3 | 0.0% | 2/61 |
| `task` | 2 | 0.0% | 2/61 |
<!-- report:end -->

## Why so few tools

An earlier version also had `grep`, `find_files`, a tmux `terminal`, a `todo_write` list and web
search. The tool-usage table above shows what the model actually did: 70% of all calls were
`bash`, and those tools were used a handful of times (or, for `terminal` and `rlm_query`, never,
so they are absent from the table). Every tool adds to the prompt on every call, so the unused
ones were removed, and sub-agents and RLM became flags you turn on when a job needs them.

## What I learned

- **A practice gain did not survive the final test.** On 5 practice tasks run twice, an
  automatic reviewer went from 0/10 to 2/10 and was cheaper, so it became the v1 default. On the
  30 final tasks v1 scored 3/30 against v0's 6/30. Five practice tasks were too few to choose a
  default on.
- **The reviewer's approval is a signal; its findings were not acted on.** In the final run,
  3 of the 12 runs it approved passed and none of the 17 where it found problems did: the main
  agent could not fix what the reviewer reported.
- **Offered tools are not used tools.** The model never chose `rlm_query` on its own, yet RLM
  works well when asked to use it: 5/5 against 1/5 for truncation on a 5.2M-character log, at 2%
  of the cost.
- **Self-improvement found real bugs but no wins.** In each round tern read its own failed runs
  in a sealed, offline container and proposed one change to its own code. Both changes fixed
  genuine bugs (an empty reply counted as "done"; images dropped before the model saw them) and
  passed every test, yet neither turned a failure into a pass, so both were rejected.
- **Measure the harness, not just the agent.** Some "failures" were the Mac sleeping, a network
  outage or running out of credit. Those trials were rerun on unchanged code and the originals
  kept in `bench/results/*-infra-failures/`.

## Limitations

- **Small samples**: 30 final tasks, one run per version; practice comparisons use 5 tasks × 2
  runs. A difference of a few passes is within run-to-run noise.
- **Self-reported** on a subset of Terminal-Bench 4.1 with my own runner, not a leaderboard
  submission. One model and provider (`deepseek/deepseek-v4.1-flash-1214` on OpenRouter).
- The default agent is v0's setup minus four tools v0 almost never used; it has not been
  re-benchmarked in exactly this form.

## Development

```bash
uv run pytest -q                                  # offline tests against a local fake model API
TERN_DOCKER_TESTS=1 uv run pytest tests/test_harbor_docker.py   # end to end in a container
bash scripts/e2e_check.sh                         # live checks of the installed CLI (~$0.01)
uv run --extra bench python -m tern.bench.run --split practice --name my-run   # needs Docker
```

Project history and every experiment: [docs/dev-log.md](docs/dev-log.md). MIT licence.
