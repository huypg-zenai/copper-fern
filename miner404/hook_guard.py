"""Render-time hook guard: find code that would run at render time with the live renderer / scene /
camera, so such a module is REJECTED (never shipped), not stripped. Text / token scan only; the module is never run.

Why: Three.js calls Object3D.onBeforeRender / onAfterRender (and Material.onBeforeRender, onBeforeCompile, the shadow
hooks) with the renderer, scene and camera. A module that reads the camera there is view-dependent: the R9 field
has 7 LLM-written camera hooks, all on one prompt, which an audit can read as judge
gaming (DQ risk). The official render service already turns OBJECT hooks into no-ops before rendering
(404-gen-subnet @47d21d0c render-service-js/src/render-pool.js:366-374) but not material hooks; the source
text stays in the audited module either way. `addEventListener` is covered too: the 'added' event hands the module
the scene it is added to. A survey found 0 hits in the leader's 128 R8 modules and in all 1,248 of our outputs.

Why reject, not strip: a hook is usually a helper function plus an assignment; removing the assignment leaves the
camera maths in the source as dead code, and cutting JS statements is riskier than a reject. A reject costs the
module, and the caller keeps its last valid candidate (never None). Every module without a hit is unchanged.

Matches: the whole module text (comments and strings included) is searched for the hook names as words, once as
written and once with JS escapes decoded (\\uXXXX, \\u{X}, \\xXX), so x.onBeforeRender = ..., x["onAfterRender"],
{ onBeforeRender() {} } and on\\u0042eforeRender are all caught. A mention in a comment or label text is a reject
too: over-flagging is the safe side, and the survey found no such mention in the clean corpora. A plain text scan
needs no lexer, so a lexer mis-read (regex v division) cannot hide a hook.
Residuals: a name built at run time ("onBefore" + "Render", `on${x}Render`), and other per-frame entry points
that get the camera (a replaced THREE.LOD update, THREE prototype patching) are not seen; generated modules have no
reason for them, and the official no-op still covers object hooks.

CALLERS: attach_checked returns (source unchanged, "render_hook:<names>") for a hit. That module must NOT be shipped:
check hook_guard.is_reject(reason) (or shippable()) wherever a module is chosen for shipping."""
from __future__ import annotations

import re

HOOK_NAMES = ("onBeforeRender", "onAfterRender", "onBeforeShadow", "onAfterShadow", "onBeforeCompile",
              "addEventListener")
REASON_PREFIX = "render_hook:"
_ANY = re.compile(r"\b(?:" + "|".join(HOOK_NAMES) + r")\b")
_ESC = re.compile(r"\\u\{([0-9a-fA-F]{1,6})\}|\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2})")


def _decode_escapes(source: str) -> str:
    def one(m: re.Match) -> str:
        code = int(next(g for g in m.groups() if g is not None), 16)
        return chr(code) if code <= 0x10FFFF else m.group(0)
    return _ESC.sub(one, source)


def render_hooks(source: str) -> list[str]:
    """Sorted unique hook names found in the module text, as written or with JS escapes decoded (empty = clean)."""
    found = set(_ANY.findall(source))
    if "\\" in source:
        found.update(_ANY.findall(_decode_escapes(source)))
    return sorted(found)


def shippable(source: str) -> bool:
    """False when the module carries a render-time hook (do not ship it; keep the last valid candidate)."""
    return not render_hooks(source)


def is_reject(reason: str) -> bool:
    """True for an attach_checked reason that means: do not ship this module (keep the last valid candidate)."""
    return reason.startswith(REASON_PREFIX)
