# PROGRESS

## Decisions
- 2026-12-22 Provider: SiliconFlow (`siliconflow/fp8`) for deepseek/deepseek-v4.1-flash-1214,
  checked on the OpenRouter endpoints API: $0.075/M in, $0.30/M out, $0.0015/M cached in,
  tools supported. DeepSeek direct is $0.15 / $0.60 / $0.003, so it is the second choice.
  Requests pin `provider.order=[siliconflow/fp8]`, `allow_fallbacks=false`.
- 2026-12-22 BLOCKER: this OpenRouter account's settings filter out both choices
  (SiliconFlow = "provisional provider", DeepSeek = "paid model training" guardrail).
  StepFun (`stepfun/fp8`, same price as SiliconFlow) passes the filters and works.
  2026-12-22 user chose StepFun. Default provider is now `stepfun/fp8`, no fallbacks.
- Python 3.12 via uv. Runtime deps: httpx only (rich added in Phase 7).
- All tools run through one `Exec` interface (run a shell command), so the same tool code
  works locally and inside a benchmark container.

## Phase status
- [x] Phase 1 Core (2026-12-22)
- [x] Phase 2 Benchmark connection (2026-12-22)
- [x] Phase 3 Caching (2026-12-22)
- [x] Phase 4 Basic score
- [x] Phase 5 Reliability (2026-12-23)
- [ ] Phase 6 Improve
- [ ] Phase 6A Sub-agents, RLM, images (added 2026-12-24)
- [ ] Phase 6B Self-improvement (added 2026-12-24)
- [x] Phase 7 additions: plan mode, /plan /undo /compact, web tools (off in benchmark)
- [x] Phase 7 CLI (2026-12-23, done before Phase 6)
- [ ] Phase 8 Final score
- [ ] Phase 9 Release

## Spend
Running log is `~/.tern/spend.jsonl`. `tern --spend` prints the total.

## Log
- 2026-12-22 Phase 1 done. 40 offline tests pass (fake SSE server). Live smoke test
  (`--provider stepfun/fp8`, fix a one-line bug): done in 5 calls, 9s, 7,740 tokens in,
  69% cached, $0.0003.
- 2026-12-22 Phase 2 (in progress). Harbor 0.31 adapter `tern.bench.harbor_agent:TernAgent`:
  agent loop on host, every tool call via `environment.exec` in the task container
  (wrapped in the container's `timeout`, since Harbor's timeout leaves the process running).
  Code-level guard refuses tool calls that mention /tests, /solution or the benchmark's
  site/repo. Per-trial cap clamped to $0.50; practice trials capped at 50 in the runner.
  Docker integration test (own `hello` task + fake API) passes: guard, timeout, persistent
  cwd/env, verifier reward 1. 53 offline tests pass.
- Dataset: 66 tasks in terminal-bench@4.1.0, all images amd64-only (run under emulation on
  this arm64 Mac). With Docker at 7.7 GiB only 35 fit; user is raising Docker to 12 GiB
  (56 fit). Task lists not picked yet.
- 2026-12-22 Docker memory raised to 12 GiB (Docker reports 11.7 GiB) at the user's request;
  backup of the settings file at settings-store.json.bak-tern. 56 of 66 tasks eligible
  (10 excluded: GPU, >10 CPUs or >11.7 GiB). Seed 41 → 15 practice + 30 final in
  bench/splits.json, committed before any benchmark run.
- 2026-12-22 practice-01 attempt 1 on cumulative-layout-shift failed before the agent started
  (Harbor: agent lacks `skills` capability; $0, no model calls). Added skill support (skills
  listed in the system prompt) and fixed summary reading run.json. Attempt discarded, rerun.
- 2026-12-22 practice trial 1 (cumulative-layout-shift): agent finished (56 calls, 1054s,
  $0.0523, 97% cache) but the verifier crashed: `os.pidfd_open` → ENOSYS. Cause: Docker's
  Rosetta amd64 emulation lacks pidfd_open (native arm64 has it). QEMU emulation has it but
  ran a CPU test 20x slower (23.6s vs 1.2s), which would break verifier timeouts, so Rosetta
  stays. New selection rule: exclude tasks whose test folder mentions "pidfd" (7 tasks,
  3 of them were selected). Re-ran selection with the same seed 41 → 51 eligible,
  15 practice + 30 final. No final task had been run. The unverifiable trial is kept in
  bench/results/practice-00-unverifiable and counts toward the 50 practice trials (1 used).
- 2026-12-22 practice-01 trial 2 (cargo-flight-dispatch): clean run, reward 0, 14 calls,
  449s agent time, $0.0321, 89% cache. Seen: 2 tool calls with truncated JSON arguments
  (likely output-token limit hit mid-call) → Phase 6 candidate: detect finish_reason=length.
- 2026-12-22 Phase 2 practice-01 done (6 scored trials, 0 passed, $0.739, mean $0.123/task,
  median ~$0.03, cache 99%). Endings: 3 "model said done", 2 token-limit bug (reply hit
  max_tokens=16000 with no tool call → treated as done), 1 stopped by the $0.50 cap
  (layout-config-recreation, $0.43, 409 calls, endless exploration). Practice trials used:
  7/50. Total spend $0.79. Next: fix finish_reason=length handling, then Phase 3.
- [x] Phase 2 complete.
- 2026-12-22 Fix: finish_reason=length no longer ends the run; model is told it was cut off (max 3 in a row). 56 tests pass.
- 2026-12-22 Phase 3 done. (1) Prefix stability: system prompt + tool definitions built once,
  history append-only; tests assert each request starts with the previous request byte for
  byte. Cache hit rate reported per call (CLI), per trial (tern-summary.json) and per run
  (summary.json); practice-01 averaged 99%. (2) Tool output > 10k chars → 4k head + 4k tail,
  full text saved to <state>/outputs/N.txt (read_file output not re-saved). (3) At 150k
  context tokens (TERN_COMPACT_AT) the model writes a summary, sent with the same tools and
  tool_choice=none so the prefix stays cached; history becomes system + original request +
  summary + recent ~60k chars verbatim, cut at an assistant message. Full transcript kept.
  Live check: StepFun accepts tool_choice=none with tools ($0.00001). 65 tests + Docker pass.
- 2026-12-23 Phase 5 done (built while final-v0 runs from a frozen worktree ~/tern-v0 at
  v0-baseline, so the baseline code can't change mid-run). Added: `terminal` tool (tmux on a
  private socket, start/send/read/close; installs tmux in the container if missing), `todo_write`
  tool; wrap-up note once at 80% of the time limit OR the cost cap (cost is the binding limit
  in benchmark runs: time limits are ~8 h); loop warning on the 3rd identical failing call
  (keyed on raw arguments); finish gate: first "done" → one requirement/path/format check
  (on for headless + benchmark, `finish_gate=false` agent kwarg / --no-finish-gate to disable).
  System prompt mentions the new tools. 75 offline tests + Docker test pass. tmux installed
  on this Mac via Homebrew for the tests.
- 2026-12-23 Phase 7 done ahead of Phase 6 (Phase 6 needs practice runs, which can't share
  Docker with the 18 h final-v0 run without risking memory pressure on the baseline).
  Interactive CLI on rich: streamed markdown (re-rendered live), "thinking…" indicator,
  coloured diffs for edit_file/write_file, per-turn + session footer (tokens, cache %, cost),
  sessions saved after every turn to ~/.tern/sessions, /help /cost /model /clear /resume /exit,
  `--resume ID`, Ctrl-C stops a turn and repairs open tool calls. Install: one command,
  `uv tool install <path-or-git-url>` (verified into a temp tool dir; installed binary ran a
  live prompt for $0.0002). 82 offline tests pass.
- 2026-12-23 final-v0 infra failure: Mac went to sleep (Low Power Sleep, battery) 05:45-16:54
  local during biped-contact-dynamics; Harbor's agent timeout is wall-clock, so it fired
  (AgentTimeoutError) after 2479 s of awake time. Record moved to
  bench/results/final-v0-infra-failures/ ($0.1334 spent, still counted); task to be rerun
  once the main pass ends. Rule: only tasks lost to the machine sleeping are rerun.
  `caffeinate -dims -w <runner pid>` now keeps the Mac awake for the rest of the run.
- 2026-12-23 final-v0 PAUSED: OpenRouter account out of prepaid credit ($10 bought, $10.15
  used; ~$8.31 of that predates this project). tern's spend log ($1.8371) matches OpenRouter's
  weekly usage for the key ($1.8388). cad-model hit HTTP 402 at call 483 → moved to
  final-v0-infra-failures ($0.3659 counted). Stopped the run during coq-block-bound (no result,
  will rerun). Counted so far: atrx-vep-crispr PASS, batched-eval-parity fail,
  bun-sourcemap-leak fail. Waiting for the user to add credits.
- 2026-12-24 Runner gets an OpenRouter credit check before each task (stops cleanly if credit
  < $0.60). Copied the same runner file into the ~/tern-v0 baseline worktree (harness only;
  agent code there is still exactly v0-baseline). User is adding $20 of credit; the baseline
  resumes automatically once the balance is ≥ $5.
- 2026-12-24 User added Phases 6A, 6B and Phase 7/9 additions (saved verbatim in PLAN.md).
  Order: finish final-v0 → Phase 6 → 6A → 6B → Phase 7 additions → Phase 8 → 9. Code for 6A
  and the Phase 7 additions is built offline while Docker is busy.
  Practice-trial estimate: 7 used; Phase 6 ~10, 6A ~10, 6B up to ~25 → ~52, over the 50 cap.
- 2026-12-24 User raised the practice-trial cap from 50 to 60 (runner enforces it).
- 2026-12-24 6A: --reasoning low|medium|high (env TERN_REASONING, bench kwarg). Live check: StepFun accepts it but effort had no visible effect (digit-sum question: 241/189/198 reasoning tokens for low/medium/high, all correct). Default: not sent.
- 2026-12-24 6A: `task` tool (sub-agents explore/worker/reviewer; own history, step + cost cap,
  charged to the parent's budget via SubBudget; no nested sub-agents; short report only;
  TERN_SUB_MODEL/TERN_SUB_PROVIDER; off by default, TERN_SUBAGENTS=1). `view_image` tool:
  default model reads images (checked live: StepFun endpoint described a test image correctly,
  $0.00006), so the image is appended as a user message after tool results; TERN_VISION_MODEL
  switches to "describe with another model". Unknown model prices are now fetched from
  OpenRouter's endpoints API (the pessimistic fallback had made any non-table SUB/VISION model
  unusable under small caps). Benchmark guard now wraps every tool, including ones added in
  build_agent. 94 offline tests + Docker test pass.
- 2026-12-24 6A: rlm_query tool (root model writes Python against `context` in a separate worker process; llm_query/llm_query_batch to a sub-model; FINAL(); limits: steps, cost via SubBudget, 300 s per step, depth 1). Worker: whitelisted modules, reduced builtins, scrubbed env, temp cwd, escape-pattern refusal — a guard rail, not a sandbox (it runs on the host). Off by default (TERN_RLM=1). 100 offline tests pass.
- 2026-12-24 6A RLM vs truncation (bench/results/rlm-vs-truncation.json, `python -m tern.bench.rlm_eval`):
  synthetic log 5.2M chars ≈ 2.25M tokens (2.31 chars/token measured), > the 1M window.
  Truncation (head+tail 2.0M chars ≈ 870k tokens): 1/5 correct, $0.0770. RLM: 5/5, $0.0014.
  Truncation only got the fact inside its head; said the middle facts were absent; wrong argmax;
  empty answer on the count (likely spent its output budget reasoning). Caveat: RLM solved every
  question with code alone (calls == steps, no llm_query) — these are grep-able questions, so this
  shows RLM beats truncation, not that it beats plain grep in the agent. First attempt failed:
  StepFun rejected 2.4M chars (≈1.04M tokens) as input_invalid; probe calls cost $0.039.
- 2026-12-24 Phase 7 additions: plan mode (/plan [task]; edits blocked, note on each user message;
  system prompt + tools unchanged so the cache survives), /undo (per-turn checkpoint of files touched
  by write_file/edit_file; restores them and rolls back the conversation; warns that bash effects
  aren't undone; interactive only), /compact (on-demand summary), web_search + web_fetch (Firecrawl
  v2 — v1 now returns 410; plain-HTTP fetch fallback without a key; need approval; on in the CLI,
  --no-web to drop, never in benchmark mode). Checked live: search, scrape, plain fetch.
  107 offline tests + Docker test pass.
- 2026-12-24 Phase 6 fix (found offline, $0): grep tool searched node_modules/.git/.venv etc. when
  ripgrep is installed (rg only honours .gitignore; the host has no rg, so tests used the grep
  fallback). Now passes explicit -g '!dir' excludes. Caught by running the suite in a Linux container.
- 2026-12-24 6B harness (tern/bench/selfimprove.py): tern runs on the host, tools via DockerExec in a
  --network none container holding only a cleaned export of tern/ + tests/ (no bench runner, task
  selection, evals, splits, results, PROGRESS/PLAN, git history) and tern's own transcripts of scored
  practice failures (no verifier output). Checked: no final-task name appears in the sandbox; 94
  tests pass inside it. Patch → git worktree branch selfimprove/rN → offline tests gate → practice
  comparison with `run.py --agent-src` (counts toward the 60-trial cap) → `decide` applies the
  keep rule (more passes, or same passes at ≥20% lower cost). Every round logged in
  bench/selfimprove/log.jsonl.
- 2026-12-24 final-v0: a network outage (DNS failures) hit the last 9 tasks: photonic-waveguide-routing
  stopped with "giving up after 6 attempts" after 18 calls, and 8 tasks failed in 4-10 s when their
  containers could not start. Records moved to bench/results/final-v0-infra-failures/*.network-outage.json
  (kept); those 9 are being rerun with the unchanged v0 code. Before the outage: 4/21 passed.
- 2026-12-24 Phase 6 fix ($0): connection failures (DNS, refused, connect timeout) never reach the
  server, so they are now retried for up to 15 min (backoff to 30 s) on their own budget instead of
  counting toward the 5 normal retries. The agent's time limit still bounds the wait.
- 2026-12-25 **Phase 4 done. final-v0 (tag v0-baseline): 6/30 passed (20.0%), $4.5006 total, $0.150/task,
  cache hit 97%.** Statuses: 28 done, 2 budget (hit $0.50 cap). Passed: atrx-vep-crispr,
  embedding-drift-monitor, layout-config-recreation2, mvcc-lsm-compaction, protein-autointerp-disulfide,
  satb-audio-transcription. Infrastructure failures rerun with unchanged code (records kept in
  bench/results/final-v0-infra-failures): Mac sleep (biped-contact-dynamics), OpenRouter credit ran out
  (cad-model), network outage (9 tasks), battery hibernation (shadow-relay). Transcripts not read.
- 2026-12-25 User approved the whole practice plan (Phase 6 ref 10 trials, 6A 5, 6B up to 2×10 + proposals; ~$6 expected, $25 worst case); stop and ask if practice spend passes $10 (total logged spend $16.08). Spend at approval: $6.08.
- 2026-12-26 Phase 6 reference started, then STOPPED after 4 trials (bench/results/phase6-preimagefix,
  kept, counts toward the cap: formal-crypto fail $0.129, freight-dispatch-shift fail $0.048,
  layout-config-recreation fail/budget $0.453, legacy-utility-triage fail/budget $0.2245).
  Bug in the new view_image tool: legacy-utility-triage loaded 123 screenshots (21 MB of base64)
  which stayed in context forever; the pre-call cost estimate counted that base64 as text
  (≈$0.53 for the images alone) and stopped the run at $0.22 of a $0.50 cap. Fix: estimates count
  an image as ~1,500 tokens; past 8 images in context, all but the newest 2 become a text note
  (batched, so one cache miss per 6 images). Reference restarted from scratch on the fixed code.
- 2026-12-27 Phase 6 reference (fixed code, compare set, 2 passes): phase6-ref-a 0/5 $1.6604,
  phase6-ref-b 0/5 $1.5492 → 0/10, $3.21, $0.321/trial. All trials ended "done" except 2 budget
  (layout-config-recreation, vllm-deepseek-streaming in ref-b). Practice trials used: 21/60. Total spend $10.15.
- 2026-12-27 6A, first attempt stopped after 2 trials (bench/results/phase6a-tools-offered, kept:
  formal-crypto fail $0.293, freight-dispatch-shift fail $0.114). With task + rlm_query merely
  offered, the model never called either. User wants sub-agents and RLM as main features, so they
  are now built into how tern works (all switchable, off by default until measured):
  1. Review gate (TERN_REVIEW_GATE / --ak review=true): at the first "done", a fresh verifier
     sub-agent (read-only tools + bash, told not to touch anything outside /tmp) checks the work
     against the original task and the closing claim; cap min($0.05, 10% of run cap), 30 steps.
     Its report replaces the self-check text; falls back to the self-check if the reviewer fails.
     Targets the observed failure mode: all 10 reference trials ended "done, verified" yet failed.
  2. RLM hint: when output is trimmed and rlm_query is on, the note names rlm_query + saved path.
  3. System-prompt rules for when to use explore/reviewer sub-agents and rlm_query (fixed per run,
     so caching is unaffected).
  The Docker test caught a NameError in the new summary fields that would have crashed every
  trial; fixed. Live check (primes task, $0.01): verifier ran and reported no problems. 114 offline
  tests + Docker test pass.
- 2026-12-27 6A integrated run stopped after 1 trial (bench/results/phase6a-integrated-noreport, kept:
  formal-crypto fail $0.372). The review gate ran a verifier but silently fell back to the self-check:
  the verifier most likely hit its 30-step/$0.05 limit and produced no text (a direct live check of
  review_gate worked and caught a real bug for $0.0003). Fix: a sub-agent stopped by a limit gets one
  final no-tools call to report what it found; the gate's outcome is now always in tern-summary.json
  (review_outcome). Restarting 6A on this code. 115 offline tests + Docker test pass.
- 2026-12-27 **6A result** (phase6a-integrated: subagents + rlm + review gate, compare set ×1):
  0/5, $1.5453, $0.309/trial vs reference 0/10, $0.321/trial (−4%, within noise; below the 20%
  keep threshold). The verifier ran in 4/5 trials (layout-config-recreation never claimed done) and
  hit its 30-step limit every time ($0.013–0.027 each), but produced concrete findings each time
  (e.g. solution tested only against its own re-implementation; wrong reason codes reproduced with a
  mock server). tern did not use the explore sub-agent or rlm_query on its own in any trial.
  Per the plan's rule ("turn off by default anything that doesn't help"), these stay OFF by default
  in benchmark mode for now. Practice trials used 29/60. Spend $12.71.
- 2026-12-27 User chose to test a longer reviewer (80 steps, cap min($0.08, 16% of run cap)) on the compare set ×1, and approved total spend up to $20 (was $16.08). Spend now $12.71.
- 2026-12-28 6A longer reviewer (phase6a-review80: subagents + rlm + review gate with 80 steps,
  cap min($0.08, 16%)): **1/5** (formal-crypto PASS $0.463), $1.6282, $0.326/trial. Reference 0/10
  ($0.321); 30-step version 0/5 ($0.309). Verifier: 80 steps/$0.061 (formal-crypto), 9 steps/done
  (freight), 80 steps (legacy), not reached on the 2 budget-stopped tasks. First pass on the
  compare set in 16 trials, but one pass in 5 is not yet evidence. Spend $14.34; practice trials 34/60.
  Step 8 (task tool spec from the user) is on branch step8-spawn-tool, not merged yet so the
  6A runs stay on one code version.
- 2026-12-27 User chose to repeat the 80-step reviewer run once (phase6a-review80-b) for a 2×5 sample matching the reference; Step 8 merge after.
- 2026-12-28 **6A decision.** phase6a-review80-b: 1/5 (legacy-utility-triage PASS $0.084), $1.0334.
  Review gate (80 steps) over 2×5: **2/10, $2.66, $0.266/trial** vs reference **0/10, $3.21,
  $0.321/trial** (2 more passes, 17% cheaper). Keep rule met → sub-agents + RLM + review gate are now
  ON by default in benchmark mode (harbor kwargs default true) and in the CLI (--no-subagents,
  --no-rlm, --no-review to turn off). Attribution: both passes came with deep verifier runs (80 and
  74 steps); tern called `task` only twice in 10 trials (both failed) and rlm_query never, so the gain
  is from the review gate, not from the model choosing sub-agents/RLM. Small sample (2/10 vs 0/10):
  reported as such. Spend $15.37; practice trials 39/60.
- 2026-12-28 Merged Step 8 (task tool: description + prompt; default sub-agent = fresh copy of the
  parent with the same system prompt and all tools but `task`; auto-approves; returns its final text).
  The review gate keeps the parent's approval rules (nobody approved it; headless without --yes it
  cannot run bash). Docker test now passes --ak review=false (it tests plumbing with a scripted
  model). 120 offline tests + Docker test pass. Note: the 6A runs used the task tool before Step 8;
  it was called in 2 of 10 trials.
- 2026-12-28 User approved Phase 6B: up to 2 rounds, total spend up to $24 (spend now $15.37). Current-version results reused: phase6a-review80, phase6a-review80-b (2/10, $0.266/trial).
- 2026-12-28 6B round 1 proposal ($0.1254): hypothesis "an empty model reply was treated as a finished
  answer" (empty replies in 6 of 8 failures; in both freight-dispatch-shift runs the run ended `done`
  on an empty reply with no deliverable). Change: empty replies get EMPTY_REPLY_NOTE and never open
  the finish/review gate; >3 in a row → status error. +3 tests. Harness bug: the first patch held test
  caches and mismatched paths and did not apply; fixed make_patch (+test), rebuilt the same change
  from tern's sandbox (no new model calls), tests pass in ~/tern-si/r1. Now running selfimprove-r1-a/b.
- 2026-12-29 **6B round 1 rejected.** selfimprove-r1-a 1/5 ($1.6942), selfimprove-r1-b 1/4 ($1.2255):
  1/9, $2.92 vs current 2/10, $2.66. The 10th trial was stopped at its start because the verdict was
  fixed (a free 10th pass would only tie 2/10 at a higher cost); `decide` now allows an early verdict
  only in that case (+test). The empty-reply fix worked as designed: both freight-dispatch-shift runs
  ended `error: model returned 4 empty replies in a row` (5 and 15 min) instead of a false `done`, but
  it did not turn any failure into a pass. Branch selfimprove/r1 kept for the record, not merged.
  Spend $18.42; practice trials 48/60.
- 2026-12-29 6B round 2 proposal ($0.1139): hypothesis "freshly viewed images were pruned before the
  model saw them" — _prune_images counted images from the current turn, so a turn that requested
  more than KEEP_IMAGES images lost most of them before the next call; transcripts show the model
  re-viewing the same crop up to 39 times (layout runs: 861 and 180 view_image turns, both budget).
  Change: images after the last assistant message are never pruned. Tests pass in ~/tern-si/r2.
  Running selfimprove-r2-a/b.
- 2026-12-30 **6B round 2 rejected.** selfimprove-r2-a 1/5 ($1.6080, legacy PASS), selfimprove-r2-b 0/4
  ($1.1197): 1/9, $2.73 vs current 2/10, $2.66; verdict fixed after 9 (a free 10th pass = 2/10 tie at a
  higher cost). The runner had also stopped itself: OpenRouter credit $0.37 < one trial's cap. The
  image fix did not change layout-config-recreation (572 view_image calls, budget stop; then budget again).
- **Phase 6B done (2 rounds, both rejected).** Kept version = Phase 6A defaults (sub-agents + RLM +
  80-step review gate), 2/10 at $0.266/trial on the compare set. Both tern-proposed fixes were real,
  general bugs (empty reply counted as done; images pruned before being seen) but neither turned a
  failure into a pass in 2×5 trials. Branches selfimprove/r1 and /r2 kept for the record, not merged.
  Spend $21.26 of the $24 approved; practice trials 57/60. OpenRouter credit is $0.37.
- 2026-12-29 User approved Phase 8: run v1 on the 30 final-test tasks twice (final-v1-a, final-v1-b); total spend must stay within $45.
- 2026-12-29 Phase 8 started: final-v1-a/b running from a frozen checkout of tag v1 (~/tern-v1).
  Phase 9 prep (local only): secret scan of all history — neither real key appears anywhere, 0
  key-pattern hits, no secret files tracked (CI + gitleaks + MIT licence exist since Phase 0).
  Before publishing: commit author email is a local hostname address, and results files contain
  /Users/... paths. README draft with results spliced in by `tern.bench.report` (new: RLM eval
  table, 6B rounds table, README marker splicing; +3 tests). v1 numbers pending.
- 2026-12-31 User decided against a second final run: Phase 8 reports final-v1-a only (one run of 30), next to final-v0. A watcher stops final-v1-b the moment it starts.
- 2026-12-31 **Phase 8 done.** final-v1-a: **3/30 (10%), $5.5967, $0.187/task**, cache 97%, 28.6 h
  vs final-v0 6/30, $4.50. Both passed 2 tasks; v0-only 4, v1-only 1 (cad-model). One cad-model
  trial lost to a drained-battery hibernation, rerun on v1 (record in final-v1-infra-failures).
  Review gate in the final run: approved 12 (3 passed), found problems 17 (0 passed), not reached
  1. The model made 0 task and 0 rlm_query calls. final-v1-b was not run (user decision); its one
  trial was stopped before any model call, folders removed.
- Phase 9 drafts (local, not published): README updated from generated results (headline, final
  table, review-gate table, lessons rewritten to match); bench/WRITEUP.md write-up + 3 resume bullets.
- 2026-12-31 **Phase 9 done; published.** Public repo https://github.com/manya-m/tern (main, tags
  v0-baseline and v1, branches selfimprove/r1 and /r2). History rewritten before the push: author
  `Manya Lamba <manyalamba.xo@gmail.com>` on all commits, home paths → ~, PLAN.md removed (kept
  locally, git-ignored); backup of the old history at ~/tern-backup-before-rewrite.git. gitleaks:
  one documented false positive allowlisted (public CPython GPG fingerprint); CI green (tests +
  secret scan). Demo GIF via vhs. scripts/e2e_check.sh: 21/21 live checks of the installed CLI pass
  (first two runs failed one check that demanded edit_file; tern had fixed the file via bash, so
  the check now tests the outcome). Total spend $27.37 of $45.
- 2026-12-31 **Lean v2 (not re-benchmarked).** Tool usage over 61 trials (bench/results/tool-usage.json):
  70% bash; grep/find_files 7 calls, todo_write 4, terminal 0. Removed grep, find_files, terminal,
  todo_write and the web tools; the task tool is now only the Step 8 fresh-copy design (explore/
  worker/reviewer types removed); sub-agents, RLM and the review gate are opt-in (`--subagents`,
  `--rlm`, `--review`; harbor kwargs default false), because the lean setup scored best on the final
  test. Headless prints `[review] …` when the review gate runs. Agent 3,008 → 2,647 lines; 121
  offline tests + Docker test pass; scripts/e2e_check.sh now runs tern from the repo with its own
  TERN_HOME (it had reinstalled the user's `tern` while they were using it) — 19/19 pass. README
  rewritten around the result; PROGRESS.md moved here. Raw v0 final transcripts were lost when the
  tern-v0 worktree was removed (results files intact).
- 2026-12-31 **Readable approvals.** bash now requires a `description` (one plain sentence for a
  non-programmer); the UI leads with it, shows the raw command dimmed, and `tern/approval.py` adds
  warnings (deletes files, admin rights, downloads and runs code, git history/remote, installs
  software, stops programs, permissions/disks). The prompt spells out y/n/a, and "a" covers both
  edit tools. Headless output shows the description too. 127 offline tests + Docker test pass;
  live checks 19/19 (the model wrote a description for every bash call).
- 2027-01-02 **tern-ts benchmarked: 6/30, $6.31** (self-reported, same 30 final tasks, model,
  provider and $0.50 cap as the Python runs; Python tern: 6/30, $4.50). Harbor runs it through
  `tern/bench/harbor_ts_agent.py` (`run.py --agent tern-ts`), a frozen copy of tern-ts at f6d5611.
  Passed: atrx-vep-crispr, coq-block-bound, embedding-drift-monitor, hof-topology-interpenetration,
  layout-config-recreation2, mvcc-lsm-compaction. Ten first attempts were re-run and archived in
  bench/results/final-ts/first-attempt/: 8 lost to a network outage (getaddrinfo ENOTFOUND for 15
  min each) and 2 where node exited silently mid-run (event loop ran dry with a model call pending;
  fixed in tern-ts 01aef26, entry file swapped into the frozen copy from task 20 on). No re-run
  passed. Two re-run trials (pretrain-shard-corruption, protein-autointerp-disulfide) were SIGKILLed
  from outside with no Harbor timeout or error recorded; cause not found, counted as fails; the
  adapter now logs whether Harbor cancelled it. Their spend is in the spend log but not in the
  results total. Also: nicer terminal look in both versions (welcome box, spinner, gutters, ✗ for
  failures, turn time); manual /compact keeps ~8k chars instead of 60k; tern-ts
  scripts/full_check.sh (93/94 live on first run; the miss found the /compact issue).
  Total spend $34.52 of $45.
