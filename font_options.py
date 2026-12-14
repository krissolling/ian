"""Test settings on one specific file, with repeatable measurements and an optional preview."""

import json
import math
import re
from typing import Literal

import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.recordingPen import RecordingPen
from mcp.types import CallToolResult, ImageContent, TextContent

import agent_tools as A
import catalogue_store
import fontsim as F
import specimens
import tools


def _storeys(font, gid, letter):
    draw = RecordingPen()
    font.draw_glyph_with_pen(gid, draw)
    bounds = BoundsPen(None)
    draw.replay(bounds)
    pen = F.FlattenPen(None)
    draw.replay(pen)
    pen._closePath()
    if not pen.p or not bounds.bounds:
        return None
    gl = F.Glyph(
        np.concatenate(pen.p),
        np.concatenate(pen.q),
        np.concatenate(pen.straight),
        bounds.bounds,
        font.get_glyph_h_advance(gid),
    )
    return F.storey_a(gl) if letter == "a" else F.storey_g(gl)


def _resolve(name):
    lib = tools.library()
    store = catalogue_store.get(lib)
    if re.fullmatch(r"[0-9a-f]{64}:\d+", name):
        if not store:
            raise LookupError("Build the source catalogue to resolve a source_id.")
        return store.face(name)
    face = A.exact(name)
    if store and store.current:
        uid = store.ids.get(face["id"])
        if not uid:
            raise LookupError(
                "This measured face has changed. Look up a current source_id with catalogue_fonts."
            )
        return store.face(uid)
    return face


def _settings(spec, axes, search_axis):
    if search_axis in axes:
        raise LookupError("Either pin an axis or search it, not both.")
    for tag in [*axes, *([search_axis] if search_axis else [])]:
        if tag not in spec:
            raise LookupError(
                f"No {tag} axis on this file. Look for another source_id using catalogue_fonts with axes=['{tag}']."
            )
        a = spec[tag]
        if tag in axes and not a["min"] <= axes[tag] <= a["max"]:
            raise LookupError(f"{tag} must be between {a['min']} and {a['max']}.")
    if not search_axis:
        return [axes]
    a = spec[search_axis]
    grid = {float(x) for x in np.linspace(a["min"], a["max"], 17)}
    grid.add(a["default"])
    if search_axis == "wght":
        grid.update(x for x in range(100, 1000, 100) if a["min"] <= x <= a["max"])
    return [{**axes, search_axis: x} for x in sorted(grid)]


def _runs(font, lines, features):
    shaped = [A.shape(font, line, features) for line in lines]
    widths = [
        sum(p.x_advance for p in run.glyph_positions) / font.face.upem for run in shaped
    ]
    if min(widths) <= 0:
        raise A.Unverified("nonpositive advance")
    return shaped, widths


def _letter(font, char, features, lines, runs):
    single = A.shape(font, char, features)
    if len(single.glyph_infos) != 1:
        return None
    gid = single.glyph_infos[0].codepoint
    # Verify that the isolated drawing occurs for this letter in the actual copy.
    positions = {
        (i, p) for i, line in enumerate(lines) for p, c in enumerate(line) if c == char
    }
    actual = {
        (i, g.cluster)
        for i, r in enumerate(runs)
        for g in r.glyph_infos
        if g.codepoint == gid
    }
    if not positions <= actual:
        return None
    return _storeys(font, gid, char)


def font_options(
    name: str,
    lines: list[str],
    axes: dict[str, float] | None = None,
    features: list[str] | None = None,
    letter: Literal["a", "g"] | None = None,
    storeys: Literal[1, 2] | None = None,
    search_axis: str | None = None,
    min_saving_pct: float | None = None,
    max_drift_pct: float | None = None,
    max_em: list[float] | None = None,
    k: int = 4,
    preview: bool = False,
) -> CallToolResult:
    """Test a specific face name or catalogue source_id on your actual lines.
    Pin axes and features, or sample search_axis such as wdth, wght or opsz.
    For a different a or g, include it in the lines and request letter and storeys.
    Checks single stylistic alternates and their effect in context. Savings and absolute
    drift limits apply to every line relative to the same file at default settings.
    max_em gives a width limit per line. Preview draws the first line at equal size.
    With wght and a drift limit the heaviest qualifying sample is first."""
    A.validate_lines(lines)
    A.validate_tags(features or [])
    if not 1 <= k <= 8:
        raise LookupError("Use k between 1 and 8.")
    if (letter is None) != (storeys is None) or (
        letter and not any(letter in t for t in lines)
    ):
        raise LookupError(
            "Supply letter and storeys together and include the letter in your copy."
        )
    if max_em is not None and (
        len(lines) != len(max_em) or not all(math.isfinite(v) and v > 0 for v in max_em)
    ):
        raise LookupError("Use one positive max_em per line.")
    for limit in [min_saving_pct, max_drift_pct]:
        if limit is not None and (not math.isfinite(limit) or limit < 0):
            raise LookupError("Percentage constraints must be finite and nonnegative.")
    f = _resolve(name)
    spec = {a["tag"]: a for a in f["caps"]["axes"]}
    settings = _settings(spec, axes or {}, search_axis)
    declared = set(f["caps"]["gsub"] + f["caps"]["gpos"])
    base = dict.fromkeys(features or [], True)
    if not base.keys() <= declared:
        raise LookupError(
            "Undeclared features: " + ", ".join(sorted(base.keys() - declared))
        )
    tags = [None]
    if letter:
        tags.extend(
            sorted(
                t
                for t in declared - base.keys()
                if re.fullmatch(r"ss(?:0[1-9]|1[0-9]|20)|cv\d\d|salt", t)
            )
        )
    try:
        font = A.open_font(f)
        reference, widths = _runs(font, lines, {})
    except A.Unverified as exc:
        raise LookupError(
            f"Default settings cannot shape the supplied copy ({exc})."
        ) from exc
    options = []
    checked = skipped = 0
    for coords in settings:
        font.set_variations(coords)
        for tag in tags:
            checked += 1
            enabled = {**base, **({tag: True} if tag else {})}
            try:
                runs, values = _runs(font, lines, enabled)
                if letter and _letter(font, letter, enabled, lines, runs) != storeys:
                    continue
                effects = []
                for t in enabled:
                    off, _ = _runs(font, lines, {**enabled, t: False})
                    if any(
                        A._signature(a) != A._signature(b)
                        for a, b in zip(off, runs, strict=True)
                    ):
                        effects.append(t)
                if tag and tag not in effects:
                    continue
            except (A.Unverified, ValueError, RuntimeError, ArithmeticError):
                skipped += 1
                continue
            changes = [100 * (b / a - 1) for a, b in zip(widths, values, strict=True)]
            if max_em and any(v > m for v, m in zip(values, max_em, strict=True)):
                continue
            if min_saving_pct is not None and -max(changes) < min_saving_pct:
                continue
            if max_drift_pct is not None and max(map(abs, changes)) > max_drift_pct:
                continue
            options.append(
                dict(
                    axes=coords,
                    features=list(enabled),
                    effective=effects,
                    line_em=[round(x, 6) for x in values],
                    change_pct=[round(x, 4) for x in changes],
                    glyph_ids_changed=any(
                        [i.codepoint for i in a.glyph_infos]
                        != [i.codepoint for i in b.glyph_infos]
                        for a, b in zip(reference, runs, strict=True)
                    ),
                )
            )
            if letter:
                options[-1].update(letter=letter, storeys=storeys)

    def priority(row):
        if search_axis == "wght":
            return -row["axes"]["wght"]
        if search_axis == "wdth" or min_saving_pct is not None:
            return max(row["change_pct"])
        return max(map(abs, row["change_pct"]))

    options.sort(key=priority)
    results = options[:k]
    report = dict(
        status="ok" if results else "no_verified_setting",
        name=f["name"],
        source_id=f.get("uid"),
        default_em=[round(x, 6) for x in widths],
        checked=checked,
        unverified=skipped,
        results=results,
        note="Advances at equal size. Axes are sampled. Storey counts are outline estimates. Effective tags changed glyphs or positioning on the supplied copy.",
    )
    extra = []
    if preview and results:
        rows = [("Base", f)] + [(str(j), f) for j in range(1, len(results) + 1)]
        recipes = {
            str(j): dict(axes=r["axes"], features=dict.fromkeys(r["features"], True))
            for j, r in enumerate(results, 1)
        }
        try:
            png = specimens._sheet(
                rows,
                lines[0],
                {},
                min(56, max(12, round(1700 / len(lines[0])))),
                recipes,
            )
            extra.append(ImageContent(data=png, mimeType="image/png"))
        except LookupError:
            report["preview_note"] = "Preview unavailable. Try a shorter first line."
    return CallToolResult(
        content=[TextContent(text=json.dumps(report, ensure_ascii=False)), *extra]
    )
