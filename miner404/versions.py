from dataclasses import replace

from .budget import PRICING, THREE_M  # B0-3M-A
from .pipeline import Draft, StagePlan, Step
from .prompts import PLAYBOOK

_CHAIN = StagePlan(
    drafts=(
        Draft(start='plain', model='gpt-6.1-sol', effort='high'),
    ),
    steps=(
        Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), focus=('materials', 'shape'), fallback=('gpt-6.1-sol', 'high'), info=('gate',)),
        Step(rewrites=(('gpt-6-astra', 'high'),), focus=('materials', 'shape'), fallback=('gpt-6.1-sol', 'xhigh'), info=('gate',)),
        Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), info=('gate',)),
        Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), info=('gate',)),
        Step(rewrites=(('gpt-6-astra', 'high'),), fallback=('gpt-6.1-sol', 'xhigh'), info=('gate',)),
        Step(rewrites=(('gpt-6.1-sol', 'max'),), fallback=('gpt-6.1-sol', 'xhigh'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6-astra', 'high'),), fallback=('gpt-6.1-sol', 'xhigh'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), patch=True, info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), patch=True, info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), patch=True, info=('gate',), gate_views=1, nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), patch=True, info=('gate',), gate_views=1, nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), patch=True, info=('gate',), gate_views=1, nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), patch=True, info=('gate',), gate_views=1, nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
    ),
    draft_keep=1,
    fill=0.999,
    render_cap=76,
    keep_dark=True,
)

# The third and the fifth rewrite also get the viewer's order of importance (prompts.PLAYBOOK).
ACTIVE_PLAN = replace(_CHAIN, steps=tuple(replace(step, nudge=step.nudge + PLAYBOOK) if index in (2, 4) else step
                                          for index, step in enumerate(_CHAIN.steps)))

# B0-elm: the ONE tilt switch. "b0" = the upstream plan above with tilt off;
# "b0_tilt_b15" = the upstream's own lean (15 degrees, height < 0.5 x width or depth, plan fill) on the final module
# only, 0 extra renders; "b0_tilt_flat" = our photo-matched tilt for flat objects only
# (miner404/tilt_switch.py), capped at 15 degrees (the ship profile); "b0_tilt_flat22" = the test
# profile, capped at 22; "b0_tilt_photo" = the photo-matched tilt on ALL objects the tool tilts (height <= 0.7 x
# width or depth), capped at 22.
PLANS = {"b0": ACTIVE_PLAN, "b0_tilt_b15": replace(ACTIVE_PLAN, tilt="b15"),
         "b0_tilt_flat": replace(ACTIVE_PLAN, tilt="flat"),
         "b0_tilt_flat22": replace(ACTIVE_PLAN, tilt="flat", tilt_max=22),
         "b0_tilt_photo": replace(ACTIVE_PLAN, tilt="photo", tilt_max=22)}
ACTIVE = "b0_tilt_b15"
ACTIVE_PLAN = PLANS[ACTIVE]

# B0-3M-A: the 3 M plan, chosen by the ONE budget switch
# (budget.THREE_M: credits_per_prompt under 5,000,000 in the bundled pricing.json). The draft as above; steps 0-8 full
# Sol xhigh rewrites (step 0 'shape', step 1 'materials'; PLAYBOOK at 2 and 4, the missing-detail nudge
# from 5); no Astra, no max; steps 9-11 patch rewrites with the same nudge; the 2-view gate. From step 7 on a step that
# does not fit at xhigh falls back to Sol high; a step that does not fit at all ends the chain (pipeline.advance).
# GPT62: when on, gpt-6.2-sol writes ONLY the full rewrites of steps 0-8 and their fallback;
# the redraft, the patch steps, the final unstretch, the gate, select, critique, notes and repairs stay gpt-6.1-sol.
# It needs the gpt-6.2 rows in the bundled pricing.json; without them the rewrites stay on gpt-6.1-sol.
GPT62 = False
WRITE = "gpt-6.2-sol" if GPT62 and "gpt-6.2-sol" in PRICING["models"] else "gpt-6.1-sol"
# GPT62_DRAFT: when on, gpt-6.2-sol writes the 3 M plan's draft (the first call: the same request, only the model
# differs) and nothing else; the redraft, the draft's repair and every later call stay as set here. It needs the
# gpt-6.2 rows in the bundled pricing.json; without them the draft stays on gpt-6.1-sol.
GPT62_DRAFT = True
DRAFT = "gpt-6.2-sol" if GPT62_DRAFT and "gpt-6.2-sol" in PRICING["models"] else "gpt-6.1-sol"
_DETAIL = _CHAIN.steps[5].nudge
# FINAL_PICK: when on, the 3 M plan ends with the last choice between the finished module and the first draft
# (final_pick.py: two gpt-6.1-sol calls, only when the budget still has room for both; else the finished module).
FINAL_PICK = True
PLAN_3M = replace(PLANS[ACTIVE], final_pick=FINAL_PICK,
                  drafts=tuple(replace(draft, model=DRAFT) for draft in PLANS[ACTIVE].drafts), steps=(
    Step(rewrites=((WRITE, 'xhigh'),), focus=('shape',), info=('gate',)),
    Step(rewrites=((WRITE, 'xhigh'),), focus=('materials',), info=('gate',)),
    *(Step(rewrites=((WRITE, 'xhigh'),), info=('gate',), nudge=PLAYBOOK if index in (2, 4) else _DETAIL if index >= 5 else '',
           fallback=(WRITE, 'high') if index >= 7 else None) for index in range(2, 9)),
    *(Step(rewrites=(('gpt-6.1-sol', 'xhigh'),), fallback=('gpt-6.1-sol', 'high'), patch=True, info=('gate',), nudge=_DETAIL)
      for _ in range(3)),
))
PLANS["b0_3m"] = PLAN_3M
if THREE_M:
    ACTIVE_PLAN = PLAN_3M
