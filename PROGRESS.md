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
- [ ] Phase 2 Benchmark connection
- [ ] Phase 3 Caching
- [ ] Phase 4 Basic score
- [ ] Phase 5 Reliability
- [ ] Phase 6 Improve
- [ ] Phase 7 CLI
- [ ] Phase 8 Final score
- [ ] Phase 9 Release

## Spend
Running log is `~/.tern/spend.jsonl`. `tern --spend` prints the total.

## Log
- 2026-12-22 Phase 1 done. 40 offline tests pass (fake SSE server). Live smoke test
  (`--provider stepfun/fp8`, fix a one-line bug): done in 5 calls, 9s, 7,740 tokens in,
  69% cached, $0.0003.
