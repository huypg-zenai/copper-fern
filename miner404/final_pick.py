"""The last choice between the two modules a run has already made: the finished module and the first draft. A
quality pick between our two reconstructions, asked with the same text as the step gate; nothing here changes either
module.

Both are taken as the chain made them (its own wrapper, before the final wrap) and rendered from the four near-front
cameras of FRONT_JUDGE (30 degrees left, 30 degrees right, slightly below,
slightly above). One model call shows the reference and the four views of both modules (finished module as model 1),
a second call the same with the two modules swapped, and each call answers per view with the step gate's own question
and penalty scale (prompts.JUDGE_SYSTEM / JUDGE_USER). The views are then read as the gate's comparisons are meant to
be: a view whose preference turns with the order is dropped; the mean gap over the views kept must exceed DRAW_GAP;
two bad modules are a draw; with three or more views that prefer one side, they must agree (SPLIT_AGREEMENT).

The draft replaces the finished module ONLY when that reading prefers it. A missing or unreadable reply, a draw, a
split, a draft that is the same model as the finished one, a draft with a render-time hook or a whole-object stretch,
a render that fails, no room in the budget, a request that would be too large or a provider error reply: the
finished module stays (Pipeline.choose). A chosen draft gets the same final wrap as the finished module
(Pipeline.final_wrap). The cameras are near-front only, so a draft that looks better from the
front and worse from behind can be kept: an ordinary best of two."""
from __future__ import annotations

import json
import re
from typing import Any

from . import hook_guard, prompts

VIEWS = (("front_left", "slightly left of the front"), ("front_right", "slightly right of the front"),
         ("front_below", "the front, from slightly below"), ("front_above", "the front, from slightly above"))
DRAW_GAP = 0.7
BOTH_BAD_AVG = 8.0
BOTH_BAD_GAP = max(1.5, DRAW_GAP)
SPLIT_AGREEMENT = 0.65
SPLIT_MIN_SIGNED = 3
NEUTRAL = (5.0, 5.0)  # a call without a readable answer: every view is dropped
MAX_BODY = 7 * 1024 * 1024  # request bodies over 8 MiB are refused; images and text stay under this
_WRAPPER_START = "\nfunction __drawCalls404(root) {"  # where the module text ends and the shared wrapper begins


def question() -> str:
    """The step gate's question and penalty scale, asked once for all four views, with one answer per view."""
    lines = prompts.JUDGE_USER.format(angle_desc="X").split("\n")
    first = lines.index("Penalty 0-10:")
    last = next(i for i, line in enumerate(lines) if line.startswith("10 = "))
    scale = "\n".join(lines[first:last + 1])
    ask = next(line for line in lines if line.startswith("Which model"))
    answer = ", ".join(f'"{name}": {{"penalty_1": <0-10>, "penalty_2": <0-10>}}' for name, _ in VIEWS)
    return ("You see two 3D models, each rendered from the four angles named above (model 1 and model 2 per view).\n"
            "The reference image shows the target object.\n\n"
            f"For EACH view separately: {ask}\n\n{scale}\n\n"
            f'Output: {{{answer}, "issues": "<brief>"}}')


def schema() -> dict:
    pair = {"type": "object", "additionalProperties": False, "required": ["penalty_1", "penalty_2"],
            "properties": {"penalty_1": {"type": "integer"}, "penalty_2": {"type": "integer"}}}
    return {"format": {"type": "json_schema", "name": "view_penalties", "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": [name for name, _ in VIEWS] + ["issues"],
        "properties": {**{name: pair for name, _ in VIEWS}, "issues": {"type": "string"}}}}}


def content(target: dict[str, Any], first: list[str], second: list[str]) -> list[dict[str, Any]]:
    """The reference, then per view model 1's image and model 2's image (image data URLs, in VIEWS order)."""
    parts: list[dict[str, Any]] = [{"type": "input_text", "text": "Reference image (target object):"}, target]
    for (name, where), one, two in zip(VIEWS, first, second, strict=True):
        parts += [{"type": "input_text", "text": f"View {name} (rendered from {where}). 3D model 1:"},
                  {"type": "input_image", "image_url": one, "detail": "high"},
                  {"type": "input_text", "text": f"View {name} (rendered from {where}). 3D model 2:"},
                  {"type": "input_image", "image_url": two, "detail": "high"}]
    parts.append({"type": "input_text", "text": question()})
    return parts


def body_size(instructions: str, parts: list[dict[str, Any]]) -> int:
    return len(instructions) + sum(len(p.get("text", "")) + len(p.get("image_url", "")) for p in parts) + 4096


def read(text: str | None) -> dict[str, tuple[float, float]] | None:
    """Per-view (penalty_1, penalty_2), or None when any view is missing or out of 0-10."""
    match = re.search(r"\{.*\}", text or "", re.S)
    if match is None:
        return None
    try:
        answer = json.loads(match.group(0))
    except ValueError:
        return None
    if not isinstance(answer, dict):
        return None
    found = {}
    for name, _ in VIEWS:
        pair = answer.get(name)
        if not isinstance(pair, dict):
            return None
        one, two = pair.get("penalty_1"), pair.get("penalty_2")
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 10 for x in (one, two)):
            return None
        found[name] = (float(one), float(two))
    return found


def views(a_first: dict[str, tuple[float, float]] | None, b_first: dict[str, tuple[float, float]] | None) -> list[dict]:
    """Per view: A's and B's penalty averaged over both orders; dropped when the two orders disagree on the sign of
    the gap or a call has no readable answer. A is model 1 in `a_first`, B is model 1 in `b_first`."""
    found = []
    for name, _ in VIEWS:
        failed = a_first is None or b_first is None
        a_ab, b_ab = NEUTRAL if a_first is None else a_first[name]
        b_ba, a_ba = NEUTRAL if b_first is None else b_first[name]
        gap_ab, gap_ba = a_ab - b_ab, a_ba - b_ba
        found.append({"view": name, "weight": 1.0, "pen_a": (a_ab + a_ba) / 2, "pen_b": (b_ab + b_ba) / 2,
                      "gap_ab": gap_ab, "gap_ba": gap_ba, "failed": failed,
                      "dropped": failed or (gap_ab > 0 and gap_ba < 0) or (gap_ab < 0 and gap_ba > 0)})
    return found


def verdict(found: list[dict]) -> tuple[str, str]:
    """'A', 'B' or 'draw' from the views kept, with the reason."""
    kept = [v for v in found if not v["dropped"]]
    if not kept:
        return "draw", f"all {len(found)} views dropped"
    total = sum(v["weight"] for v in kept)
    pen_a = sum(v["weight"] * v["pen_a"] for v in kept) / total
    pen_b = sum(v["weight"] * v["pen_b"] for v in kept) / total
    gap = pen_a - pen_b
    if (pen_a + pen_b) / 2.0 >= BOTH_BAD_AVG and abs(gap) <= BOTH_BAD_GAP:
        return "draw", f"A {pen_a:.2f} B {pen_b:.2f}: both bad"
    if abs(gap) <= DRAW_GAP:
        return "draw", f"A {pen_a:.2f} B {pen_b:.2f}: gap {abs(gap):.2f} <= {DRAW_GAP}"
    for_a = for_b = 0.0
    signed = 0
    for v in kept:
        if v["pen_a"] == v["pen_b"]:
            continue
        signed += 1
        if v["pen_a"] > v["pen_b"]:
            for_b += v["weight"]
        else:
            for_a += v["weight"]
    agreement = abs(for_a - for_b) / (for_a + for_b) if for_a + for_b else 1.0
    if signed >= SPLIT_MIN_SIGNED and agreement < SPLIT_AGREEMENT:
        return "draw", f"split A {for_a:.1f} B {for_b:.1f}: agreement {agreement:.2f}"
    choice = "A" if gap < 0 else "B"
    return choice, f"A {pen_a:.2f} B {pen_b:.2f}: gap {gap:+.2f} -> {choice}"


def module_text(source: str) -> str:
    """The model's own module inside a wrapped source (the wrapper differs between the chain and the shipped fit)."""
    at = source.find(_WRAPPER_START)
    return source if at < 0 else source[:at]


def unusable(final: str, draft: str, stretched: bool) -> str:
    """Why the draft cannot be chosen ('' when it can). `stretched`: the draft scales its whole object unevenly."""
    if not draft:
        return "no draft"
    if module_text(draft) == module_text(final):
        return "same module"
    if not hook_guard.shippable(draft):
        return "draft has a render-time hook"
    if stretched:
        return "draft stretches the whole object"
    return ""
