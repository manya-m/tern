## Results (self-reported, 30-task subset of Terminal-Bench 4.1)

| run | tasks | passed | pass rate | total cost | cost / task | cache hit | wall time |
|---|---|---|---|---|---|---|---|
| final-v0 | 30 | 6 | 20.0% | $4.50 | $0.150 | 97% | 23.1 h |
| final-v1-a | 30 | 3 | 10.0% | $5.60 | $0.187 | 97% | 28.6 h |

### Per task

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

## Ablations (practice tasks, not the final-test set)

| configuration | trials | passed | total cost | cost / trial |
|---|---|---|---|---|
| lean agent (reference) | 10 | 0 | $3.21 | $0.321 |
| + sub-agents, RLM, 30-step review gate | 5 | 0 | $1.55 | $0.309 |
| + sub-agents, RLM, 80-step review gate (v1) | 10 | 2 | $2.66 | $0.266 |

### Review gate in final-v1-a

| reviewer verdict | trials | passed the hidden tests |
|---|---|---|
| approved | 12 | 3 |
| found problems | 17 | 0 |
| not reached | 1 | 0 |

Sub-agent (`task`) calls the model chose to make: 0; `rlm_query` calls: 0.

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

## Tool usage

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
