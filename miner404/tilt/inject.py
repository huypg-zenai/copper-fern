"""Post-generation JavaScript module injector for whole-object +X tilt and unit-box re-fit.

Clean-room ES-module wrapper:
    1. Locates the module's top-level ``export default`` using a lexical scanner
       that respects JS comments, strings, template literals, and regex literals.
    2. Wraps the default generator without mutating the original code's
       geometries or relying on vendor-specific helper names.
    3. At runtime:
       - Measures the unrotated root's precise AABB;
       - Applies +X rotation only when ``height <= max_height_ratio * max(width, depth)``;
       - Re-centers the ROTATED object at ``(0, 0, 0)``, applies uniform scaling,
         and fits BOTH precise and non-precise ``THREE.Box3`` strictly inside
         ``[-box_fill/2, +box_fill/2]^3`` (default ``[-0.4975, +0.4975]^3``);
       - On any exception or post-fit sanity failure, detaches and returns the
         untouched untilted original object.
    4. Idempotent (``inject(inject(s, a), a) == inject(s, a)``), deterministic,
       and fail-safe (any parse/validation/size error leaves ``js_source`` unchanged).

Credit: post-hoc whole-object +X viewpoint tilt idea from the R9 leader team
(and TiltGilt/MeshHarbor); clean-room implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re


_WRAP_BEGIN = "/*__TILT_WRAP_BEGIN__*/"
_WRAP_END = "/*__TILT_WRAP_END__*/"
_MARK_STRIP_EXPORT = "/*__TILT_STRIP_EXPORT__*/"
_MARK_ORIG_EXPORT_PREFIX = "/*__TILT_ORIG_EXPORT__*/"
_MARK_SPEC_EXPORT_PREFIX = "/*__TILT_SPEC_EXPORT__*/"

_IDENT_START = re.compile(r"[A-Za-z_$]")
_IDENT_PART = re.compile(r"[A-Za-z0-9_$]")

# Tokens immediately preceding a `/` that introduce a regex literal rather than division.
_REGEX_PREV_KEYWORDS = frozenset({
    "return", "case", "throw", "in", "instanceof", "typeof", "void",
    "delete", "new", "yield", "await", "of", "do", "else", "export", "default",
})
_REGEX_PREV_PUNCT = frozenset({
    "(", "[", "{", ",", ";", ":", "=", "!", "?", "&", "|", "^",
    "~", "+", "-", "*", "%", "<", ">", "=>",
})


@dataclass(frozen=True)
class InjectConfig:
    """Runtime and safety configuration for JS tilt injection."""

    max_height_ratio: float = 0.7
    box_fill: float = 0.995
    max_angle: float = 22.0
    max_bytes: int | None = None

    def __post_init__(self) -> None:
        if not (0.0 < self.max_height_ratio <= 2.0):
            raise ValueError(f"max_height_ratio must be in (0, 2], got {self.max_height_ratio}")
        if not (0.5 <= self.box_fill < 1.0):
            raise ValueError(f"box_fill must be in [0.5, 1.0), got {self.box_fill}")
        if not (0.0 < self.max_angle <= 90.0):
            raise ValueError(f"max_angle must be in (0, 90], got {self.max_angle}")
        if self.max_bytes is not None and self.max_bytes <= 0:
            raise ValueError(f"max_bytes must be positive when set, got {self.max_bytes}")


DEFAULT_INJECT_CONFIG = InjectConfig()


@dataclass(frozen=True)
class _Token:
    kind: str  # "ident" | "punct" | "other"
    text: str
    start: int
    end: int
    depth: int


def _tokenize_js(src: str) -> list[_Token] | None:
    """Lex JS enough to locate top-level ``export`` statements safely.

    Returns None on unterminated strings/comments/templates or negative brace depth.
    """
    tokens: list[_Token] = []
    n = len(src)
    i = 0
    depth = 0
    # Track template literal nesting: each entry is the brace depth at which `${` opened.
    tmpl_brace_stack: list[int] = []

    def _allows_regex() -> bool:
        if not tokens:
            return True
        prev = tokens[-1]
        if prev.kind == "ident":
            return prev.text in _REGEX_PREV_KEYWORDS
        if prev.kind == "punct":
            return prev.text in _REGEX_PREV_PUNCT
        return False

    while i < n:
        ch = src[i]

        # Whitespace
        if ch in " \t\r\n\f\v":
            i += 1
            continue

        # Line comment
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue

        # Block comment
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            end = src.find("*/", i + 2)
            if end == -1:
                return None
            i = end + 2
            continue

        # Single / double quoted string
        if ch == "'" or ch == '"':
            quote = ch
            start = i
            i += 1
            closed = False
            while i < n:
                c = src[i]
                if c == "\\":
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    closed = True
                    break
                if c in "\r\n":
                    return None
                i += 1
            if not closed:
                return None
            tokens.append(_Token("other", "STR", start, i, depth))
            continue

        # Template literal
        if ch == "`":
            start = i
            i += 1
            closed = False
            while i < n:
                c = src[i]
                if c == "\\":
                    i += 2
                    continue
                if c == "`":
                    i += 1
                    closed = True
                    break
                if c == "$" and i + 1 < n and src[i + 1] == "{":
                    tmpl_brace_stack.append(depth)
                    depth += 1
                    i += 2
                    closed = True
                    break
                i += 1
            if not closed:
                return None
            tokens.append(_Token("other", "TMPL", start, i, depth))
            continue

        # Regex literal
        if ch == "/" and _allows_regex():
            start = i
            i += 1
            in_class = False
            closed = False
            while i < n:
                c = src[i]
                if c == "\\":
                    i += 2
                    continue
                if c == "[":
                    in_class = True
                elif c == "]":
                    in_class = False
                elif c == "/" and not in_class:
                    i += 1
                    while i < n and src[i].isalpha():
                        i += 1
                    closed = True
                    break
                elif c in "\r\n":
                    return None
                i += 1
            if not closed:
                return None
            tokens.append(_Token("other", "REGEX", start, i, depth))
            continue

        # Resume template literal when closing `${ ... }`
        if ch == "}" and tmpl_brace_stack and depth - 1 == tmpl_brace_stack[-1]:
            tmpl_brace_stack.pop()
            depth -= 1
            start = i
            i += 1
            closed = False
            while i < n:
                c = src[i]
                if c == "\\":
                    i += 2
                    continue
                if c == "`":
                    i += 1
                    closed = True
                    break
                if c == "$" and i + 1 < n and src[i + 1] == "{":
                    tmpl_brace_stack.append(depth)
                    depth += 1
                    i += 2
                    closed = True
                    break
                i += 1
            if not closed:
                return None
            tokens.append(_Token("other", "TMPL", start, i, depth))
            continue

        # Identifier / keyword
        if _IDENT_START.match(ch):
            start = i
            i += 1
            while i < n and _IDENT_PART.match(src[i]):
                i += 1
            tokens.append(_Token("ident", src[start:i], start, i, depth))
            continue

        # Numbers
        if ch.isdigit():
            start = i
            i += 1
            while i < n and (src[i].isalnum() or src[i] in "._"):
                i += 1
            tokens.append(_Token("other", "NUM", start, i, depth))
            continue

        # Multi-char punctuation relevant to regex disambiguation
        if ch == "=" and i + 1 < n and src[i + 1] == ">":
            tokens.append(_Token("punct", "=>", i, i + 2, depth))
            i += 2
            continue

        # Braces
        if ch == "{":
            tokens.append(_Token("punct", "{", i, i + 1, depth))
            depth += 1
            i += 1
            continue
        if ch == "}":
            depth -= 1
            if depth < 0:
                return None
            tokens.append(_Token("punct", "}", i, i + 1, depth))
            i += 1
            continue

        tokens.append(_Token("punct", ch, i, i + 1, depth))
        i += 1

    if depth != 0 or tmpl_brace_stack:
        return None
    return tokens


@dataclass(frozen=True)
class _DefaultExportMatch:
    kind: str  # "named_fn" | "expr" | "specifier"
    export_start: int
    replace_end: int
    target_name: str | None
    original_slice: str = ""
    replacement_prefix: str = ""


def _find_default_export(src: str) -> _DefaultExportMatch | None:
    """Find the single top-level ES default export in ``src``, or return None."""
    tokens = _tokenize_js(src)
    if tokens is None:
        return None

    matches: list[_DefaultExportMatch] = []
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        if tok.depth == 0 and tok.kind == "ident" and tok.text == "export":
            if i + 1 >= n:
                return None
            nxt = tokens[i + 1]

            # Case 1 & 2: `export default ...`
            if nxt.kind == "ident" and nxt.text == "default":
                if i + 2 >= n:
                    return None
                t2 = tokens[i + 2]
                # `export default [async] function <name>(...)`
                fn_idx = i + 2
                if t2.kind == "ident" and t2.text == "async" and i + 3 < n and tokens[i + 3].text == "function":
                    fn_idx = i + 3
                if (
                    tokens[fn_idx].kind == "ident"
                    and tokens[fn_idx].text == "function"
                    and fn_idx + 1 < n
                    and tokens[fn_idx + 1].kind == "ident"
                ):
                    fn_name = tokens[fn_idx + 1].text
                    # Replace `export default ` up to start of `async`/`function`
                    matches.append(
                        _DefaultExportMatch(
                            kind="named_fn",
                            export_start=tok.start,
                            replace_end=t2.start,
                            target_name=fn_name,
                            original_slice=src[tok.start : t2.start],
                        )
                    )
                else:
                    # `export default function(...)` / arrow / expression / identifier
                    matches.append(
                        _DefaultExportMatch(
                            kind="expr",
                            export_start=tok.start,
                            replace_end=t2.start,
                            target_name=None,
                            original_slice=src[tok.start : t2.start],
                        )
                    )
                i += 2
                continue

            # Case 3: `export { foo as default }` (possibly with other named exports)
            if nxt.kind == "punct" and nxt.text == "{":
                j = i + 2
                while j < n and not (tokens[j].kind == "punct" and tokens[j].text == "}"):
                    j += 1
                if j >= n:
                    return None
                # Do not match re-exports (`export { a as default } from "..."`)
                if j + 1 < n and tokens[j + 1].kind == "ident" and tokens[j + 1].text == "from":
                    i = j + 1
                    continue
                inner = tokens[i + 2 : j]
                # Split specifiers by commas
                specs: list[list[_Token]] = []
                cur: list[_Token] = []
                for itok in inner:
                    if itok.kind == "punct" and itok.text == ",":
                        if cur:
                            specs.append(cur)
                            cur = []
                    else:
                        cur.append(itok)
                if cur:
                    specs.append(cur)

                default_local: str | None = None
                remaining_texts: list[str] = []
                for sp in specs:
                    if (
                        len(sp) == 3
                        and sp[0].kind == "ident"
                        and sp[1].kind == "ident"
                        and sp[1].text == "as"
                        and sp[2].kind == "ident"
                        and sp[2].text == "default"
                    ):
                        if default_local is not None:
                            return None
                        default_local = sp[0].text
                    else:
                        remaining_texts.append(src[sp[0].start : sp[-1].end])

                if default_local is not None:
                    end_pos = tokens[j].end
                    if j + 1 < n and tokens[j + 1].kind == "punct" and tokens[j + 1].text == ";":
                        end_pos = tokens[j + 1].end
                    orig_stmt = src[tok.start : end_pos]
                    if remaining_texts:
                        repl = f"export {{ {', '.join(remaining_texts)} }};"
                    else:
                        repl = ""
                    matches.append(
                        _DefaultExportMatch(
                            kind="specifier",
                            export_start=tok.start,
                            replace_end=end_pos,
                            target_name=default_local,
                            original_slice=orig_stmt,
                            replacement_prefix=repl,
                        )
                    )
                i = j + 1
                continue
        i += 1

    if len(matches) != 1:
        return None
    return matches[0]


def _pick_unique_ident(src: str, base: str) -> str:
    if base not in src:
        return base
    k = 1
    while f"{base}_{k}" in src:
        k += 1
    return f"{base}_{k}"


def _format_num(val: float) -> str:
    if float(val).is_integer():
        return str(int(val))
    return f"{val:.6g}"


def strip_tilt(js_source: str) -> str:
    """Remove a previously injected tilt wrapper, restoring the original module text.

    Returns ``js_source`` unchanged if no valid tilt wrapper sentinel is present.
    """
    b_idx = js_source.rfind(_WRAP_BEGIN)
    e_idx = js_source.rfind(_WRAP_END)
    if b_idx == -1 or e_idx == -1 or e_idx < b_idx:
        return js_source

    # Remove the appended wrapper block (and its single leading newline if present)
    cut_start = b_idx - 1 if b_idx > 0 and js_source[b_idx - 1] == "\n" else b_idx
    cut_end = e_idx + len(_WRAP_END)
    if cut_end < len(js_source) and js_source[cut_end] == "\n":
        cut_end += 1
    body = js_source[:cut_start] + js_source[cut_end:]

    # Restore the rewritten export header marker
    m_strip = re.search(
        re.escape(_MARK_STRIP_EXPORT) + r"/\*orig:([^*/]*)\*/",
        body,
    )
    if m_strip:
        orig_prefix = m_strip.group(1)
        return body[: m_strip.start()] + orig_prefix + body[m_strip.end() :]

    m_orig = re.search(
        re.escape(_MARK_ORIG_EXPORT_PREFIX) + r"/\*orig:([^*/]*)\*/const [A-Za-z0-9_$]+ = ",
        body,
    )
    if m_orig:
        orig_prefix = m_orig.group(1)
        return body[: m_orig.start()] + orig_prefix + body[m_orig.end() :]

    m_spec = re.search(
        re.escape(_MARK_SPEC_EXPORT_PREFIX) + r"/\*orig:([^*/]*)\*/(?:export \{[^}]*\};)?",
        body,
    )
    if m_spec:
        orig_stmt = m_spec.group(1)
        return body[: m_spec.start()] + orig_stmt + body[m_spec.end() :]

    return js_source


def _build_wrapper(
    entry_name: str,
    target_call: str,
    angle_deg: float,
    max_height_ratio: float,
    box_fill: float,
) -> str:
    ang = _format_num(angle_deg)
    ratio = _format_num(max_height_ratio)
    half_fill = _format_num(0.5 * box_fill)
    return (
        f"{_WRAP_BEGIN}\n"
        # the shipped comment says what the code does to the asset.
        f"// Whole-object pose: a low, wide object is rotated about X toward its pose in the prompt image (fixed angle,\n"
        f"// at most 22 deg), then re-centred and uniformly re-fit to the unit box (idea credited to the R9 leader team).\n"
        f"export default function {entry_name}(THREE) {{\n"
        f"  const orig = {target_call}(THREE);\n"
        # no bare `!THREE` (official static gate: THREE_ALIAS_FORBIDDEN, UnaryExpression); THREE is
        # always the generate() parameter, and only member reads of it are allowed.
        f"  if (!orig || !THREE.Group || !THREE.Box3 || !THREE.Vector3) return orig;\n"
        f"  let pivot = null;\n"
        f"  const fin = (v) => Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z);\n"
        f"  const revert = () => {{ if (pivot && orig.parent === pivot) {{ pivot.remove(orig); orig.updateMatrixWorld(true); }} return orig; }};\n"
        f"  const inUnit = (b) => !b.isEmpty() && Math.max(Math.abs(b.min.x), Math.abs(b.max.x), Math.abs(b.min.y), Math.abs(b.max.y), Math.abs(b.min.z), Math.abs(b.max.z)) <= 0.5;\n"
        f"  try {{\n"
        f"    orig.updateMatrixWorld(true);\n"
        # ONE precise vertex pass gives the box before AND after the tilt (it was
        # three passes: before, after, and a check after the fit). Each vertex goes through three's own
        # getVertexPosition / fromBufferAttribute, applyMatrix4 and expandByPoint, once with each object's world matrix
        # from before the tilt and once with the one after it, so both boxes equal Box3.setFromObject(.., true) bit for
        # bit. A root that already has a parent keeps the old separate passes (it is tested before it is moved, as
        # before). No skinned mesh reaches here: the official static gate refuses SkinnedMesh / Bone / Skeleton
        # (threeAllowlist.js THREE_DISALLOWED_KNOWN); getVertexPosition covers morph targets.
        f"    const low = (b) => {{ if (b.isEmpty()) return false; const ps = b.getSize(new THREE.Vector3()); return !(!fin(ps) || ps.y > {ratio} * Math.max(ps.x, ps.z)); }};\n"
        f"    const objs = [];\n"
        f"    const slow = orig.parent !== null;\n"
        f"    if (!slow) orig.traverse((o) => {{ if (o.geometry !== undefined) objs.push([o, o.matrixWorld.clone()]); }});\n"
        f"    let pre = null;\n"
        f"    if (slow) {{ pre = new THREE.Box3().setFromObject(orig, true); if (!low(pre)) return orig; }}\n"
        f"    pivot = new THREE.Group();\n"
        f"    const fit = new THREE.Group();\n"
        f"    pivot.add(orig);\n"
        f"    pivot.rotation.set({ang} * Math.PI / 180, 0, 0);\n"
        f"    fit.add(pivot);\n"
        f"    fit.updateMatrixWorld(true);\n"
        f"    const pb = slow ? new THREE.Box3().setFromObject(fit, true) : new THREE.Box3();\n"
        f"    if (!slow) {{\n"
        f"      pre = new THREE.Box3();\n"
        f"      const v = new THREE.Vector3(), u = new THREE.Vector3();\n"
        f"      for (const [o, m0] of objs) {{\n"
        f"        const g = o.geometry, pa = g.getAttribute('position'), m1 = o.matrixWorld;\n"
        f"        if (pa !== undefined && o.isInstancedMesh !== true) {{\n"
        f"          const mesh = o.isMesh === true;\n"
        f"          for (let i = 0, l = pa.count; i < l; i++) {{\n"
        f"            if (mesh) o.getVertexPosition(i, v); else v.fromBufferAttribute(pa, i);\n"
        f"            pre.expandByPoint(u.copy(v).applyMatrix4(m0));\n"
        f"            pb.expandByPoint(v.applyMatrix4(m1));\n"
        f"          }}\n"
        f"        }} else {{\n"
        f"          let lb;\n"
        f"          if (o.boundingBox !== undefined) {{ if (o.boundingBox === null) o.computeBoundingBox(); lb = o.boundingBox; }}\n"
        f"          else {{ if (g.boundingBox === null) g.computeBoundingBox(); lb = g.boundingBox; }}\n"
        f"          pre.union(lb.clone().applyMatrix4(m0));\n"
        f"          pb.union(lb.clone().applyMatrix4(m1));\n"
        f"        }}\n"
        f"      }}\n"
        f"      if (!low(pre)) return revert();\n"
        f"    }}\n"
        f"    if (pb.isEmpty()) return revert();\n"
        f"    const rs = pb.getSize(new THREE.Vector3());\n"
        f"    const rc = pb.getCenter(new THREE.Vector3());\n"
        f"    let mh = 0.5 * Math.max(rs.x, rs.y, rs.z);\n"
        f"    const cb = new THREE.Box3().setFromObject(fit, false);\n"
        f"    if (!cb.isEmpty()) {{\n"
        f"      const ch = Math.max(cb.max.x - rc.x, rc.x - cb.min.x, cb.max.y - rc.y, rc.y - cb.min.y, cb.max.z - rc.z, rc.z - cb.min.z);\n"
        f"      if (Number.isFinite(ch) && ch > mh) mh = ch;\n"
        f"    }}\n"
        f"    if (!(mh > 0) || !Number.isFinite(mh) || !fin(rc)) return revert();\n"
        f"    const s = {half_fill} / mh;\n"
        f"    fit.scale.setScalar(s);\n"
        f"    fit.position.set(-rc.x * s, -rc.y * s, -rc.z * s);\n"
        f"    fit.updateMatrixWorld(true);\n"
        # the precise box after the fit is s * (pb - rc), so its check needs no vertex pass; the
        # non-precise box (the one the official post-validation measures) is still measured on the fitted object.
        f"    const vh = s * Math.max(pb.max.x - rc.x, rc.x - pb.min.x, pb.max.y - rc.y, rc.y - pb.min.y, pb.max.z - rc.z, rc.z - pb.min.z);\n"
        f"    const vc = new THREE.Box3().setFromObject(fit, false);\n"
        f"    if (!(vh <= 0.5) || (!vc.isEmpty() && !inUnit(vc))) return revert();\n"
        f"    return fit;\n"
        f"  }} catch (_err) {{\n"
        f"    try {{ return revert(); }} catch (_err2) {{ return orig; }}\n"
        f"  }}\n"
        f"}}\n"
        f"{_WRAP_END}\n"
    )


def inject(
    js_source: str,
    angle: int | float,
    *,
    config: InjectConfig = DEFAULT_INJECT_CONFIG,
    max_height_ratio: float | None = None,
    box_fill: float | None = None,
    max_bytes: int | None = None,
) -> str:
    """Inject runtime +X tilt and post-rotation unit-box re-fit into a Three.js ES module.

    - Returns ``js_source`` unchanged when ``angle <= 0``, non-finite, or > ``config.max_angle``.
    - Returns ``js_source`` unchanged when no single valid top-level default export
      can be rewritten safely or when the output would exceed ``max_bytes``.
    - Idempotent: re-injecting an already-injected module replaces the existing
      wrapper cleanly instead of nesting wrappers.
    - Deterministic: identical inputs always produce byte-identical outputs.
    """
    if not isinstance(js_source, str) or not js_source.strip():
        return js_source

    try:
        angle_f = float(angle)
    except (TypeError, ValueError):
        return js_source

    if not math.isfinite(angle_f) or angle_f > config.max_angle:
        return js_source

    if angle_f <= 0.0:
        return strip_tilt(js_source)

    eff_ratio = config.max_height_ratio if max_height_ratio is None else float(max_height_ratio)
    eff_fill = config.box_fill if box_fill is None else float(box_fill)
    eff_max_bytes = config.max_bytes if max_bytes is None else max_bytes

    if not (math.isfinite(eff_ratio) and 0.0 < eff_ratio <= 2.0):
        return js_source
    if not (math.isfinite(eff_fill) and 0.5 <= eff_fill < 1.0):
        return js_source

    # Idempotence: strip our own wrapper if already present.
    base_source = strip_tilt(js_source)
    match = _find_default_export(base_source)
    if match is None:
        return js_source

    # Guard against original slices that could break comment-encoded restoration
    if "*/" in match.original_slice:
        return js_source

    entry_name = _pick_unique_ident(base_source, "__tiltEntry")

    if match.kind == "named_fn" and match.target_name is not None:
        marker = f"{_MARK_STRIP_EXPORT}/*orig:{match.original_slice}*/"
        rewritten = base_source[: match.export_start] + marker + base_source[match.replace_end :]
        target_call = match.target_name
    elif match.kind == "expr":
        orig_name = _pick_unique_ident(base_source, "__tiltOrig")
        marker = f"{_MARK_ORIG_EXPORT_PREFIX}/*orig:{match.original_slice}*/const {orig_name} = "
        rewritten = base_source[: match.export_start] + marker + base_source[match.replace_end :]
        target_call = orig_name
    elif match.kind == "specifier" and match.target_name is not None:
        marker = f"{_MARK_SPEC_EXPORT_PREFIX}/*orig:{match.original_slice}*/{match.replacement_prefix}"
        rewritten = base_source[: match.export_start] + marker + base_source[match.replace_end :]
        target_call = match.target_name
    else:
        return js_source

    wrapper = _build_wrapper(
        entry_name=entry_name,
        target_call=target_call,
        angle_deg=angle_f,
        max_height_ratio=eff_ratio,
        box_fill=eff_fill,
    )
    result = rewritten + "\n" + wrapper

    if eff_max_bytes is not None and len(result.encode("utf-8")) > eff_max_bytes:
        return js_source

    return result
