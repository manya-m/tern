# tern

A small, cheap terminal coding agent in Python. It reads code, edits files and runs commands in
your terminal, delegates to sub-agents, digs through huge outputs with a Recursive Language
Model tool, and has an independent reviewer check its work before it says "done". It was built to
solve as many [Terminal-Bench](https://www.tbench.ai) tasks as possible at the lowest cost, and
measured honestly along the way.

> **Headline (self-reported, 30-task subset of Terminal-Bench 4.1, one run each):** the simple
> v0 agent passed **6/30 for $4.50**; v1, with a reviewer sub-agent, sub-agents and RLM, passed
> **3/30 for $5.60**. The extra machinery helped on practice tasks and did not carry over.
> Every number below is generated from saved result files by `python -m tern.bench.report`.

- ~3,000 lines of Python for the agent (plus ~1,200 for the benchmark harness), two runtime
  dependencies (`httpx`, `rich`), 126 offline tests
- Any OpenAI-compatible API; measured with `deepseek/deepseek-v4.1-flash-1214` on OpenRouter
- Hard spend limits in code: per run, per sub-agent, and a lifetime total

![tern fixing two bugs in a small project, then the tests pass](demo/demo.gif)

*Recorded with [vhs](https://github.com/charmbracelet/vhs) from `demo/demo.tape`: one real run, 33 s, $0.0014.*

## Quick start

```bash
uv tool install git+https://github.com/manya-m/tern   # or, from a clone: uv tool install .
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
| final-v1-a | 30 | 3 | 10.0% | $5.60 | $0.187 | 97% | 28.6 h |

#### Per task

| task | final-v0 | final-v1-a |
|---|---|---|
| atrx-vep-crispr | ✅ $0.433 | ❌ $0.256 |
| batched-eval-parity | ❌ $0.089 | ❌ $0.105 |
| biped-contact-dynamics | ❌ $0.085 | ❌ $0.062 |
| bun-sourcemap-leak | ❌ $0.024 | ❌ $0.019 |
| cad-model | ❌ $0.158 | ✅ $0.416 |
| coq-block-bound | ❌ $0.029 | ❌ $0.044 |
| data-anonymization | ❌ $0.125 | ❌ $0.126 |
| embedding-drift-monitor | ✅ $0.034 | ✅ $0.063 |
| foodstuff-beta-activity | ❌ $0.085 | ❌ $0.061 |
| freecad-impeller | ❌ $0.056 | ❌ $0.077 |
| freecad-spring-clip | ❌ $0.093 | ❌ $0.306 |
| glycan-ms2-elucidation | ❌ $0.206 | ❌ $0.167 |
| gsea-proteomics | ❌ $0.076 | ❌ $0.107 |
| heat-pump-warranty | ❌ $0.052 | ❌ $0.072 |
| hof-topology-interpenetration | ❌ $0.070 | ❌ $0.136 |
| interleaved-vigenere | ❌ $0.045 | ❌ $0.039 |
| kv-live-surgery | ❌ $0.487 | ❌ $0.404 |
| lake-temp-glm | ❌ $0.144 | ❌ $0.202 |
| layout-config-recreation2 | ✅ $0.361 | ✅ $0.227 |
| mvcc-lsm-compaction | ✅ $0.006 | ❌ $0.006 |
| ontology-kg-querying | ❌ $0.094 | ❌ $0.171 |
| photonic-waveguide-routing | ❌ $0.033 | ❌ $0.041 |
| pretrain-shard-corruption | ❌ $0.138 | ❌ $0.211 |
| protein-autointerp-disulfide | ✅ $0.166 | ❌ $0.055 |
| retro-console-soc | ❌ $0.235 | ❌ $0.498 |
| satb-audio-transcription | ✅ $0.315 | ❌ $0.271 |
| session-window-debug | ❌ $0.020 | ❌ $0.161 |
| sglang-qwen-burst | ❌ $0.485 | ❌ $0.485 |
| shadow-relay | ❌ $0.208 | ❌ $0.474 |
| sound-change-cascade | ❌ $0.149 | ❌ $0.333 |

### Ablations (practice tasks, not the final-test set)

| configuration | trials | passed | total cost | cost / trial |
|---|---|---|---|---|
| no sub-agents/RLM/review (reference) | 10 | 0 | $3.21 | $0.321 |
| + sub-agents, RLM, 30-step review gate | 5 | 0 | $1.55 | $0.309 |
| + sub-agents, RLM, 80-step review gate (v1 default) | 10 | 2 | $2.66 | $0.266 |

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
<!-- report:end -->

## What I learned

- **A practice gain did not survive the final test.** On 5 practice tasks run twice, an
  automatic reviewer sub-agent at the first "done" went from 0/10 to 2/10 and was cheaper, so it
  became the v1 default. On the 30 final tasks v1 scored 3/30 against v0's 6/30. Five practice
  tasks were too few to choose a default on; a two-pass difference there was noise.
- **The reviewer's approval is a signal; its findings were not acted on.** In the final run,
  3 of the 12 runs it approved passed, and none of the 17 runs where it found problems did:
  the main agent did not manage to fix what the reviewer reported.
- **Offered tools are not used tools.** In 30 final tasks the model never chose to call a
  sub-agent or `rlm_query` on its own. RLM itself works well when used (5/5 vs 1/5 for
  truncation on a 5.2M-character log, at 2% of the cost), but the model has to reach for it.
- **Self-improvement found real bugs but no wins.** In each round tern read its own failed
  runs in a sealed, offline container and proposed one change to its own code. Both changes
  fixed genuine, general bugs (an empty reply counted as "done"; images removed before the model
  saw them) and passed every test, yet neither turned a failure into a pass, so both were rejected.
- **Measure the harness, not just the agent.** Several "failures" were infrastructure: the Mac
  sleeping, a network outage, running out of credit. Those trials were rerun on unchanged code
  and the originals kept in `bench/results/final-v0-infra-failures/`.

## Limitations

- **Small samples.** 30 final-test tasks, one run per version; practice comparisons use 5 tasks
  × 2 runs. A difference of a few passes is within run-to-run noise: v0 and v1 each passed
  tasks the other failed.
- **Self-reported** on a subset of Terminal-Bench 4.1 with my own runner; not an official
  leaderboard submission.
- One model and provider. Results with other models will differ.
- The agent often claims "done, verified" on work that fails the hidden tests; the reviewer
  catches some of these, not most.

## Development

```bash
uv run pytest -q                                  # offline tests, local fake model API
TERN_DOCKER_TESTS=1 uv run pytest tests/test_harbor_docker.py   # end-to-end in a container
bash scripts/e2e_check.sh                         # 21 live checks of the installed CLI (~$0.01, real API)
uv run --extra bench python -m tern.bench.run --split practice --name my-run   # needs Docker
```

MIT licence.
