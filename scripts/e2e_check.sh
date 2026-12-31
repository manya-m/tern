#!/usr/bin/env bash
# End-to-end check of the installed `tern` command against the real API.
# Every step logs its command, tern's full output and a PASS/FAIL check to a log file.
#
#   bash scripts/e2e_check.sh            # needs OPENROUTER_API_KEY; costs roughly $0.05-0.30
#
# Runs in a fresh folder under ~/tern-play, never in the repo. It runs tern straight from this repo
# with `uv run` and its own TERN_HOME, so your installed `tern`, your saved sessions and anything
# you are running are never touched. Its spending is added to your real spend log at the end.

set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
STAMP="$(date +%Y%m%d-%H%M%S)"
PLAY="$HOME/tern-play/check-$STAMP"
LOG="$HOME/tern-play/check-$STAMP.log"
CAP=0.05          # per-step spend cap, USD
PASSED=0; FAILED=0; RESULTS=()
mkdir -p "$PLAY"

log()  { printf '%s\n' "$*" | tee -a "$LOG"; }
rule() { log ""; log "================================================================"; log "$*"; log "================================================================"; }

# step NAME COMMAND...  : runs the command in $PLAY/work, logs everything, saves output in $OUT
step() {
  local name="$1"; shift
  rule "STEP: $name"
  log "\$ $*"
  log "---------------------------------------------------------------- output"
  local start=$SECONDS
  OUT="$(cd "$PLAY/work" && eval "$@" 2>&1)"
  local code=$?
  printf '%s\n' "$OUT" | tee -a "$LOG"
  log "---------------------------------------------------------------- (exit $code, $((SECONDS - start))s)"
  return 0
}

# check DESCRIPTION TEST... : evaluates the test in $PLAY/work, records PASS/FAIL
check() {
  local desc="$1"; shift
  if (cd "$PLAY/work" && eval "$@") >/dev/null 2>&1; then
    log "CHECK PASS: $desc"; PASSED=$((PASSED + 1)); RESULTS+=("PASS  $desc")
  else
    log "CHECK FAIL: $desc"; FAILED=$((FAILED + 1)); RESULTS+=("FAIL  $desc")
  fi
}

fresh() { rm -rf "$PLAY/work" && cp -R "$REPO/demo/project" "$PLAY/work"; }

rule "tern end-to-end check · $(date) · log: $LOG"
[ -n "${OPENROUTER_API_KEY:-}" ] || { log "OPENROUTER_API_KEY is not set; stopping."; exit 1; }
log "API key: set (not shown)"
SPEND_BEFORE="$(cd "$REPO" && uv run -q tern --spend 2>/dev/null)"
log "$SPEND_BEFORE (before)"
REAL_HOME="${TERN_HOME:-$HOME/.tern}"
export TERN_HOME="$PLAY/home"            # private sessions and spend log for this check
tern() { uv run -q --project "$REPO" tern "$@"; }
export -f tern
export REPO

# ---------------------------------------------------------------- start
fresh
step "tern starts (run from the repo, not installed)" "tern --help | head -3"
check "tern --help works" 'tern --help'

# ---------------------------------------------------------------- 1 headless fix + review gate
fresh
step "1. headless: fix two bugs (lean default agent)" "python3 -m unittest -q 2>&1 | tail -1; tern -p 'The tests fail. Find the bugs, fix them, and run the tests.' --yes --max-cost $CAP"
check "tests pass after tern's fix" 'python3 -m unittest -q'
check "run finished [done]" 'grep -q "\[done\]" <<<"$OUT"'
check "textstats.py was changed (by any tool)" '! cmp -s textstats.py "$REPO/demo/project/textstats.py"'

# ---------------------------------------------------------------- 2 cost cap
fresh
step "2. cost cap stops an expensive request" "tern -p 'Write an exhaustive test suite with 200 edge cases for every function, then document everything in detail.' --yes --max-cost 0.0015"
check "run stopped by the budget" 'grep -qi "budget" <<<"$OUT"'

# ---------------------------------------------------------------- 3 headless without --yes refuses writes
fresh
step "3. headless without --yes cannot write" "tern -p 'Create a file named hello.txt containing hi.' --no-finish-gate --max-cost $CAP"
check "hello.txt was NOT created" '[ ! -e hello.txt ]'

# ---------------------------------------------------------------- 4 sub-agent
fresh
step "4. sub-agent via the task tool" "tern -p 'Use the task tool: have a sub-agent list every function defined in this folder with its signature. Then give me its list.' --yes --subagents --max-cost $CAP"
check "tern called the task tool" 'grep -q "› task" <<<"$OUT"'
check "answer names word_count and top_words" 'grep -q "word_count" <<<"$OUT" && grep -q "top_words" <<<"$OUT"'

# ---------------------------------------------------------------- 5 RLM on a huge file
fresh
python3 -c "open('$PLAY/work/big.log','w').write(''.join(f'{i} INFO request ok\n' if i != 731337 else f'{i} ERROR disk /dev/sdb3 failed, reported by op=kestrel\n' for i in range(2_000_000)))"
step "5. rlm_query on a 50 MB log" "ls -lh big.log | awk '{print \$5, \$9}'; tern -p 'big.log is too big to read. Use rlm_query to find the single ERROR line and tell me the device and the operator.' --yes --rlm --max-cost $CAP"
check "tern called rlm_query" 'grep -q "› rlm_query" <<<"$OUT"'
check "answer has the device (sdb3) and operator (kestrel)" 'grep -q "sdb3" <<<"$OUT" && grep -q "kestrel" <<<"$OUT"'

# ---------------------------------------------------------------- 6 images
fresh
ffmpeg -v error -sseof -0.5 -i "$REPO/demo/demo.gif" -frames:v 1 "$PLAY/work/screen.png"
step "6. view_image on a screenshot" "tern -p 'Look at screen.png. What command was run last and what did it print?' --yes --max-cost $CAP"
check "tern called view_image" 'grep -q "› view_image" <<<"$OUT"'
check "answer mentions unittest" 'grep -qi "unittest" <<<"$OUT"'

# ---------------------------------------------------------------- 7 review gate (opt-in)
fresh
step "7. --review: an independent reviewer checks the fix" "tern -p 'The tests fail. Find the bugs, fix them, and run the tests.' --yes --review --max-cost $CAP"
check "tests pass after the fix" 'python3 -m unittest -q'
check "a reviewer sub-agent ran" 'grep -q "\[review\] \[verifier sub-agent finished" <<<"$OUT"'

# ---------------------------------------------------------------- 8 interactive: plan mode, approval, undo, cost
fresh
BEFORE_HASH="$(shasum "$PLAY/work/textstats.py" | cut -c1-40)"
step "8. interactive: /plan, then go ahead, then /undo and /cost" "printf '%s\n' '/plan Add a docstring to every function in textstats.py' 'go ahead' '/undo' '/cost' '/exit' | tern --yes --max-cost $CAP"
check "plan mode was on" 'grep -qi "plan" <<<"$OUT"'
check "/undo restored textstats.py exactly" '[ "$(shasum textstats.py | cut -c1-40)" = "'"$BEFORE_HASH"'" ]'
check "/cost printed session usage" 'grep -q "session:" <<<"$OUT"'

# ---------------------------------------------------------------- 9 interactive: approvals refused
fresh
step "9. interactive: refusing approval blocks the write" "printf '%s\n' 'Create a file named secret.txt containing x.' n n n '/exit' | tern --max-cost $CAP"
check "secret.txt was NOT created" '[ ! -e secret.txt ]'

# ---------------------------------------------------------------- 10 resume a saved session
SID="$(ls -t "$TERN_HOME/sessions" 2>/dev/null | head -1 | sed 's/\.json$//')"
step "10. resume the last saved session" "echo session: $SID; printf '%s\n' 'What did I ask you to create in this session? One line.' '/exit' | tern --resume '$SID' --max-cost $CAP"
check "resumed session remembers secret.txt" 'grep -q "secret.txt" <<<"$OUT"'

# ---------------------------------------------------------------- summary
mkdir -p "$REAL_HOME"
[ -f "$TERN_HOME/spend.jsonl" ] && cat "$TERN_HOME/spend.jsonl" >> "$REAL_HOME/spend.jsonl"
SPEND_AFTER="$(cd "$REPO" && TERN_HOME="$REAL_HOME" uv run -q tern --spend 2>/dev/null)"
rule "SUMMARY: $PASSED passed, $FAILED failed"
for r in "${RESULTS[@]}"; do log "  $r"; done
log ""
log "$SPEND_BEFORE (before)"
log "$SPEND_AFTER (after)"
log "full log: $LOG"
log "work folder: $PLAY"
[ "$FAILED" -eq 0 ]
