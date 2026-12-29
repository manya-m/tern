# tern

A small, cheap terminal coding agent in Python. It reads code, edits files and runs commands in
your terminal, delegates to sub-agents, digs through huge outputs with a Recursive Language
Model tool, and has an independent reviewer check its work before it says "done". It was built to
solve as many [Terminal-Bench](https://www.tbench.ai) tasks as possible at the lowest cost, and
measured honestly along the way.

> **DRAFT.** The v1 final-test numbers are still being measured. Every number below is generated
> from saved result files by `python -m tern.bench.report`; none is typed in by hand.

- ~3,000 lines of Python for the agent (plus ~1,200 for the benchmark harness), two runtime
  dependencies (`httpx`, `rich`), 125 offline tests
- Any OpenAI-compatible API; measured with `deepseek/deepseek-v4.1-flash-1214` on OpenRouter
- Hard spend limits in code: per run, per sub-agent, and a lifetime total

## Quick start

```bash
uv tool install git+https://github.com/<you>/tern     # or: pipx install ., uv tool install .
export OPENROUTER_API_KEY=...                          # never committed or logged by tern
tern                                                   # interactive
tern -p "make the failing test in tests/test_api.py pass" --yes --max-cost 0.50   # headless
```

Interactive commands: `/plan`, `/undo`, `/compact`, `/cost`, `/model`, `/clear`, `/resume`, `/help`.
Edits and commands ask for approval unless you pass `--yes`.

## How it works

```mermaid
flowchart LR
    U[you / benchmark] --> A[agent loop<br/>agent.py]
    A <-->|streamed chat + tool calls| M[(model API<br/>llm.py)]
    A --> T[tools<br/>bash · files · grep · tmux terminal · todo · view_image · web]
    A --> S[task tool<br/>fresh sub-agent<br/>subagent.py]
    A --> R[rlm_query<br/>Python REPL over a huge file<br/>rlm.py]
    A -->|first “done”| V[reviewer sub-agent<br/>review gate]
    V -->|findings or OK| A
    T & S & R --> E[Exec<br/>local shell or docker exec]
    A --> B[budget<br/>per-run · per-sub-agent · total]
```

- **Agent loop** (`agent.py`): ask the model, run the tool calls, feed the results back. The
  system prompt is fixed for the session and history is append-only, so prompt caching hits
  ~97% of input tokens. Long histories are compacted at 150k tokens.
- **Finish gate and review gate**: the first time the model says it is done, a read-only
  reviewer sub-agent (plus `bash` to run checks) checks the work against the task and reports
  findings; the main agent must address them before it can finish.
- **Sub-agents** (`task` tool): a fresh agent with an empty history, the same system prompt and
  every tool except `task` (no recursion). It returns only its final text. Optional types:
  `explore`, `worker`, `reviewer`. Its spending is capped and charged to the parent.
- **RLM** (`rlm_query`): instead of truncating a huge file or command output, load it into a
  sandboxed Python REPL and let the model search it with code, calling the model again on
  pieces (`llm_query`, `llm_query_batch`).
- **Reliability**: continuation when a reply is cut off at the token limit, loop detection,
  wrap-up warning at 80% of time or money, patient retries on network outages, image pruning.
- **Benchmark mode** (`tern/bench/`): a [Harbor](https://github.com/laude-institute/harbor)
  agent adapter. Tool calls run inside the task container via `docker exec`; web tools are
  off, and access to test and solution paths is blocked in code (`bench/guard.py`).

<!-- report:start -->
### Results (self-reported, 30-task subset of Terminal-Bench 4.1)

| run | tasks | passed | pass rate | total cost | cost / task | cache hit | wall time |
|---|---|---|---|---|---|---|---|
| final-v0 | 30 | 6 | 20.0% | $4.50 | $0.150 | 97% | 23.1 h |

#### Per task

| task | final-v0 |
|---|---|
| atrx-vep-crispr | ✅ $0.433 |
| batched-eval-parity | ❌ $0.089 |
| biped-contact-dynamics | ❌ $0.085 |
| bun-sourcemap-leak | ❌ $0.024 |
| cad-model | ❌ $0.158 |
| coq-block-bound | ❌ $0.029 |
| data-anonymization | ❌ $0.125 |
| embedding-drift-monitor | ✅ $0.034 |
| foodstuff-beta-activity | ❌ $0.085 |
| freecad-impeller | ❌ $0.056 |
| freecad-spring-clip | ❌ $0.093 |
| glycan-ms2-elucidation | ❌ $0.206 |
| gsea-proteomics | ❌ $0.076 |
| heat-pump-warranty | ❌ $0.052 |
| hof-topology-interpenetration | ❌ $0.070 |
| interleaved-vigenere | ❌ $0.045 |
| kv-live-surgery | ❌ $0.487 |
| lake-temp-glm | ❌ $0.144 |
| layout-config-recreation2 | ✅ $0.361 |
| mvcc-lsm-compaction | ✅ $0.006 |
| ontology-kg-querying | ❌ $0.094 |
| photonic-waveguide-routing | ❌ $0.033 |
| pretrain-shard-corruption | ❌ $0.138 |
| protein-autointerp-disulfide | ✅ $0.166 |
| retro-console-soc | ❌ $0.235 |
| satb-audio-transcription | ✅ $0.315 |
| session-window-debug | ❌ $0.020 |
| sglang-qwen-burst | ❌ $0.485 |
| shadow-relay | ❌ $0.208 |
| sound-change-cascade | ❌ $0.149 |

### Ablations (practice tasks, not the final-test set)

| configuration | trials | passed | total cost | cost / trial |
|---|---|---|---|---|
| no sub-agents/RLM/review (reference) | 10 | 0 | $3.21 | $0.321 |
| + sub-agents, RLM, 30-step review gate | 5 | 0 | $1.55 | $0.309 |
| + sub-agents, RLM, 80-step review gate (v1 default) | 10 | 2 | $2.66 | $0.266 |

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
<!-- report:end -->

## What I learned

- **An independent reviewer helped; letting the model choose sub-agents did not.** With
  sub-agents and RLM merely *offered*, the model almost never called them. Running a reviewer
  sub-agent automatically at the first "done" is what moved the practice score. It only helped
  once it had enough room (80 steps, not 30) to actually run checks.
- **Self-improvement found real bugs but no wins.** In each round tern read its own failed
  runs in a sealed, offline container and proposed one change to its own code. Both changes
  fixed genuine, general bugs (an empty reply counted as "done"; images removed before the model
  saw them) and passed every test, yet neither turned a failure into a pass, so both were rejected.
- **Measure the harness, not just the agent.** Several "failures" were infrastructure: the Mac
  sleeping, a network outage, running out of credit. Those trials were rerun on unchanged code
  and the originals kept in `bench/results/final-v0-infra-failures/`.

## Limitations

- **Small samples.** 30 final-test tasks; practice comparisons use 5 tasks × 2 runs. A
  difference of one or two passes is within run-to-run noise.
- **Self-reported** on a subset of Terminal-Bench 4.1 with my own runner; not an official
  leaderboard submission.
- One model and provider. Results with other models will differ.
- The agent often claims "done, verified" on work that fails the hidden tests; the reviewer
  catches some of these, not most.

## Development

```bash
uv run pytest -q                                  # offline tests, local fake model API
TERN_DOCKER_TESTS=1 uv run pytest tests/test_harbor_docker.py   # end-to-end in a container
uv run --extra bench python -m tern.bench.run --split practice --name my-run   # needs Docker
```

MIT licence.
