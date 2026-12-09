# Notices

## Source of this candidate (derived code ships with credit: this NOTICE and the source commit)
This candidate ("B0-elm") is derived from **morphozhub/elmhollow at commit
8bd330b14cf56eb455a29757370cfd6f595ee341** (the R9 defender's published source). All of `main.py`, `requirements.txt`
and `miner404/` except the files named below are that commit's files, byte for byte. The repository has no
licence file at that commit; this candidate reuses it with this credit.
Lineage: elmhollow is itself derived from the R8 leader whimbrel-carr-dub (Olauge-Secret/whimbrel-carr-dub, compared
at commit a64d02af233ffc666f180a6e95118f392f416aaf), so the credit extends to that project's authors.

Changes made in this candidate:
- `miner404/pipeline.py`: `chain_wrapper` no longer inserts the fixed lean of low objects by default (`lean=False`;
  the `_TILT` text stays defined); a `tilt` field on `StagePlan` (default "off") with three modes:
  "b15" = the upstream's lean on the FINAL module only: `fitted_last` builds the final module with
  the upstream wrapper, byte for byte (`lean=True`: 15 degrees, height strictly under half the width or depth, the
  plan's fill 0.999) and ships it if its render passes (0 extra renders). It is not the upstream's whole run: the
  chain's renders and the prompts stay without the lean, so the winner is chosen on unleaned renders, then leaned.
  If the leaned final's render is refused, b0's own final step runs (one more render: the unleaned final, else the
  chain module, unleaned); the upstream instead ships its chain module, which carries the lean. A renderer outage at
  that render stops the run, as upstream and b0;
  "flat" = one call to `tilt_switch.tilted` after the final fit: a flat object (height <= half its width or depth)
  is rotated by a photo-matched angle of 0 to `tilt_max` degrees (15 in the ship profile, 22 in the test profile;
  upstream: a fixed 15) and re-fitted to the plan's fill (0.999);
  "photo" = the same call, angle fit and checks, with the tilt tool's own defaults: an object whose
  height is at most 0.7 x its width or depth is rotated by a photo-matched angle of 0 to 22 degrees and re-fitted,
  centred and uniformly scaled, to the tool's box (fill 0.995); a taller object is left as it was. The check render
  must pass, else the untilted module ships.
  Two documented deviations:
  (1) a module with a render-time hook name (onBeforeRender and the like, found by the text scan
  `miner404/hook_guard.py`; the name in a comment or string also counts) is never shipped. In its place: the latest
  earlier chain best (upstream's best-so-far order) that has no hook and keeps the upstream's one-uniform-scale rule
  (`stretches_whole_object`), else the upstream's procedural fallback. This applies at the final winner, at a last
  check in `run()`, and on `run()`'s error path, which ships best-so-far only if it has no hook (upstream: always).
  A module without a hook name is handled exactly as upstream.
  (2) upstream, when the single first draft fails and two or more redrafts survive, `drafts_kept` raises an
  IndexError (it indexes the plan's drafts with the redraft names e0..e2); `run()` catches it and ships the first
  redraft, unrefined. Here the redraft starts come from `REDRAFT_STARTS` (the upstream tuple), so the chain continues
  through merge and steps (more model calls, inside the same budget and render cap).
- `miner404/prompts.py`: the Pose line telling the model that low objects are tilted automatically is removed (in
  every mode, b15 included).
- `miner404/versions.py`: `PLANS` / `ACTIVE` (`ACTIVE` names the plan that runs; "b0" = the upstream plan, tilt off).
- The 3 M budget switch "B0-3M-A". It is read from the
  bundled `pricing.json`: `budget.THREE_M` is set when `credits_per_prompt` is under 5,000,000, and not set at
  5,000,000 or more. When it is not set, every request is the same as above, byte for byte. When it is set:
  - `versions.ACTIVE_PLAN` = `PLAN_3M`: the same draft; steps 0-8 are full Sol xhigh rewrites (step 0 'shape' focus,
    step 1 'materials', PLAYBOOK at 2 and 4, the missing-detail nudge from 5); there are no Astra or max slots; steps 9-11
    are patch rewrites; Sol high is the fallback from step 7 on.
  - `pipeline.py`: every hard output cap equals its reservation (rewrites xhigh 36000, high 24000, gate asks 8192;
    `budget.worst_case` drops elm's output discount). A step runs only if its rewrite and its gate asks fit together.
    The gate's room is held while the rewrite and any repair run. A step that does not fit ends the chain. `fit_rest`
    does not lower effort. A child scored worse than its parent is not kept (`JUDGE_DRAW` 0). A patch that applies only
    some of its blocks gives no child.
  - The rule behind all this: no prompt may spend more than credits_per_prompt x (1 - SAFETY 0.06).
  - `GPT62` (a constant in `versions.py`): when it is on, gpt-6.2-sol writes only the full rewrites of steps 0-8 and their fallback, and only if the bundled
    `pricing.json` prices it. Its xhigh cap is the named constant `GPT62_REWRITE_CAP`.
  - `FINAL_PICK` (a constant in `versions.py`): when it is on, the 3 M plan ends with one last choice between the
    finished module and the first draft (`miner404/final_pick.py`, `Pipeline.finish` / `last_choice`). Both are taken
    as the chain made them and rendered from the four near-front cameras; two gpt-6.1-sol calls (ids 9700 / 9701) ask
    the step gate's question for all four views at once, once in each order, and a view whose preference turns with the
    order is dropped. The draft replaces the finished module only when the views kept prefer it by more than 0.7 on
    average and agree, and then gets the same final wrap (`Pipeline.final_wrap`: the outline fit, the tilt switch);
    anything else keeps the finished module. The two calls run only when the budget still has room for both. It is a
    quality pick between our two reconstructions, asked with the same text as the step gate. A provider error reply,
    a refused or unavailable render, or any error in this step also keeps the finished module; a call with no
    outcome yet is raised as for every other call.
  - At both limits: every call gets a record in `Pipeline.call_log` (model asked and served, tokens, credits); the
    gpt-6.2-sol keys are added to `RESERVE_OUTPUT` / `ROUND_COST`.
  - Budget is now a changed file too: `THREE_M`, `hold` / `release`, the 6.2 keys.
- `README.md`: the sentence about the lean is replaced by a note on the tilt switch.
- New: `miner404/tilt_switch.py`, `miner404/tilt/` (below), `miner404/hook_guard.py` (a render-time hook
  scan), `miner404/final_pick.py` (the last choice above), this NOTICE.

## miner404/tilt (the tilt tool)
Clean-room implementation written for this candidate. The post-hoc photo-matched whole-object tilt rule and the
elevation-matching idea are credited to the R9 team behind `forge3d-r9tilt` (TiltGilt / MeshHarbor).

## Third-party notices carried over from the upstream NOTICE.md

`miner404/patch.py` and the SEARCH/REPLACE edit request text in `miner404/prompts.py` come from a
project released under the MIT License below.

MIT License

Copyright (c) 2026 The authors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
