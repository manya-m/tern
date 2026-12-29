## Results (self-reported, 30-task subset of Terminal-Bench 4.1)

| run | tasks | passed | pass rate | total cost | cost / task | cache hit | wall time |
|---|---|---|---|---|---|---|---|
| final-v0 | 30 | 6 | 20.0% | $4.50 | $0.150 | 97% | 23.1 h |

### Per task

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

## Ablations (practice tasks, not the final-test set)

| configuration | trials | passed | total cost | cost / trial |
|---|---|---|---|---|
| no sub-agents/RLM/review (reference) | 10 | 0 | $3.21 | $0.321 |
| + sub-agents, RLM, 30-step review gate | 5 | 0 | $1.55 | $0.309 |
| + sub-agents, RLM, 80-step review gate (v1 default) | 10 | 2 | $2.66 | $0.266 |

## RLM vs truncation on a huge output

Questions about one 5.2M-character log; truncation keeps the first 2.0M characters. Model deepseek/deepseek-v4.1-flash-1214 via stepfun/fp8.

| method | correct | cost |
|---|---|---|
| truncate and ask in one call | 1/5 | $0.0770 |
| rlm_query (code over the full log) | 5/5 | $0.0014 |

## Self-improvement rounds (practice tasks)

| round | tern's hypothesis | proposal cost | current | candidate | verdict |
|---|---|---|---|---|---|
| 1 | an empty model reply was treated as a finished answer | $0.125 | 2/10, $2.66 | 1/9, $2.92 | rejected: not better |
| 2 | freshly viewed images were pruned before the model saw them | $0.114 | 2/10, $2.66 | 1/9, $2.73 | rejected: not better |
