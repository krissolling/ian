"""Optional text setting check. Operates on selected recipes, never guesses missing glyphs."""

import math
import re
from statistics import pstdev

import freetype
import numpy as np

from agent_tools import Unverified, shape
from recognition_text import settings
from recognition_index import glyph_bitmap


def validate(copy, width):
    if copy is None and width is None:
        return
    if not copy or not copy.strip() or not re.fullmatch(r"[ -~\n]{1,600}", copy):
        raise LookupError(
            "Supply up to 600 printable ASCII characters with optional line breaks."
        )
    if width is None or not math.isfinite(width) or not 1 <= width <= 100000:
        raise LookupError("Supply column_width_px in screenshot pixels (1 to 100000).")


def wrap(words, width, advance):
    """Greedy word wrapping with shaping of complete lines and no hyphenation."""
    lines = []
    line = ""
    for word in words:
        candidate = (line + " " + word).strip()
        if line and advance(candidate) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


def breaks(lines):
    return set(np.cumsum([len(s.split()) for s in lines[:-1]]).tolist())


def measure(row, copy, width, fit):
    if not fit or fit["size_px"] <= 0:
        return {"status": "no_size_estimate"}
    px = fit["size_px"]
    try:
        font, ft = settings(row["face"], row["axes"], 160)
        upem = font.face.upem

        def run(s):
            return shape(font, s, row["features"])

        def advance(s):
            return sum(p.x_advance for p in run(s).glyph_positions) * px / upem

        lines = wrap(copy.split(), width, advance)
        widths = [advance(s) for s in lines]
        if min(widths) <= 0:
            raise Unverified("invalid advance")
        gaps = []
        ink = 0.0
        cache = {}
        for s in lines:
            buf = run(s)
            prev = None
            x = 0
            for glyph, pos in zip(buf.glyph_infos, buf.glyph_positions, strict=True):
                if s[glyph.cluster].isspace():
                    prev = None
                else:
                    gid = glyph.codepoint
                    if gid not in cache:
                        a = glyph_bitmap(ft, gid)
                        if a is None:
                            raise Unverified("missing bitmap")
                        cache[gid] = float(a.sum()) / (255 * 160**2)
                    ink += cache[gid]
                    box = font.get_glyph_extents(gid)
                    if box:
                        left = x + pos.x_offset + box.x_bearing
                        if prev is not None:
                            gaps.append((left - prev) / upem)
                        prev = left + box.width
                x += pos.x_advance
        out = dict(
            status="measured",
            lines=lines,
            advances_px=[round(x, 2) for x in widths],
            overflow=any(x > width for x in widths),
            ink_per_em=round(ink * px / sum(widths), 5),
            gap_sd_em=round(pstdev(gaps), 5) if len(gaps) > 1 else None,
        )
        reference = [s for s in copy.splitlines() if s.strip()]
        if len(reference) > 1:
            a, b = breaks(reference), breaks(lines)
            out["breaks"] = dict(
                matched=len(a & b), expected=len(a), predicted=len(b), exact=a == b
            )
        return out
    except (Unverified, OSError, ValueError, RuntimeError, freetype.FT_Exception):
        return {"status": "unverified"}


def rank_by_breaks(rows):
    """Rerank close alternatives using the observed line endings. Keep visual scores intact."""
    if not rows:
        return []
    best = rows[0]["similarity"]

    def key(item):
        i, row = item
        paragraph = row["paragraph"]
        if paragraph["status"] != "measured" or paragraph["overflow"]:
            return (2, i)
        if best - row["similarity"] > 0.035:
            return (1, i)
        b = paragraph["breaks"]
        agreement = 2 * b["matched"] / (b["expected"] + b["predicted"])
        return (0, -(row["similarity"] + 0.06 * agreement), i)

    return [i for i, _ in sorted(enumerate(rows), key=key)]
