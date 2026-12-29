# Hypothesis: freshly viewed images were pruned before the model saw them

## Evidence

Simulating `Agent._prune_images()` (MAX_IMAGES=8, KEEP_IMAGES=2) over the image
messages of each transcript and checking, for every assistant turn, which images
were still present in the context it was sent:

| transcript | turns with images in context | view_image turns | max old images visible |
|---|---|---|---|
| `phase6a-review80-b__layout-config-recreation` | 1178 / 1179 | 861 | 8 |
| `phase6a-review80__layout-config-recreation` | 795 / 798 | 180 | 8 |
| `phase6a-review80__legacy-utility-triage` | 173 / 178 | 50 | 8 |

The pruning itself works as documented: in a turn where the model requests 8
images at once (e.g. `phase6a-review80-b__layout...` msg 3239 -> results at
3240-3247 -> queued user image messages 3248-3255), `_prune_images()` runs right
after appending those queued images and keeps only the newest 2, turning the
other 6 into `(image removed from context ...)` before the model ever got a
chance to look at them. In the first layout run, 17 images requested in one
turn were dropped before the next model call; the model then saw "removed"
notes and re-requested the same crops.

The transcripts show the model reacting with phrases like "Images render with a
one-step lag. Let me re-view the earlier ones." (msg 3932), "Now I can read
them." (2197), "Images render now. Let me read the remaining lines." over and
over, and requesting the same crop up to 39 times. In `layout-config-recreation-b`
it spent 1817 `view_image` calls and never wrote `config.json` before hitting the
cost cap; both layout runs ended `status: budget`. The same pattern (few images
retained, same crop re-viewed 27x) appears in the legacy-utility-triage run.

Two mechanisms make the old logic harmful in general when a turn asks for several
images:

1. All images added in the current turn were counted as candidates for
   replacement, so a turn requesting more than KEEP_IMAGES images lost most of
   them immediately.
2. Even with only one image per turn, each new image evicted all but 2 older
   ones, so models that need to compare several pictures at once are forced to
   re-view them repeatedly, burning output tokens and budget.

This is domain-general: any task using `view_image` on screenshots, plots or
multi-image comparisons is affected whenever images accumulate.

## Change

`tern/agent.py`, `Agent._prune_images()`: the newest images from the current
assistant turn (i.e. image messages that appeared after the last assistant
message, not yet seen by the model) are never pruned; only images that predate
the last assistant message are reduced to the newest `KEEP_IMAGES`. The count
threshold (`len(idx) > MAX_IMAGES`) is unchanged, so pruning still happens in
batches with the same cache behaviour.

Tests: `tests/test_vision.py` updated the existing pruning test to expect the
current-turn image to survive (`KEEP_IMAGES + 1`), and added
`test_images_requested_together_are_not_pruned_before_the_model_sees_them`
(MAX_IMAGES + 1 images requested in one turn all remain in the next request).
Full offline suite: `106 passed`.

## Expected improvement

Models looking at several screenshots/crops should see all images they
requested instead of "image removed" placeholders, so they stop re-requesting the
same images in a loop and stay within cost/time budgets. The clearest expected
effect is on the two layout runs (which spent 180–861 turns re-viewing crops and
hit the budget cap) and any task that views images in batches.

## Uncertainty

- The layout failures may also be a model capability/formatting issue: the model
  repeatedly wrote "now images render" and behaved as if earlier images were
  blank; the prune-before-view bug is a real, reproducible contributor, not
  necessarily the sole cause.
- The `legacy-utility-triage` failure was judged INCOMPLETE by its reviewer and
  may have been a genuine task miss; this change only removes one avoidable
  inefficiency there.
- Runs that never used `view_image` (freight-dispatch-shift, vllm-deepseek-
  streaming, formal-crypto) are not addressed by this change.
