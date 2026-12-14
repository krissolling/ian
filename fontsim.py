"""fontsim: index a font library and search it by glyph shape or proportions.

    uv run fontsim.py index [DIR ...]            # build the local visual index
    uv run fontsim.py list [QUERY]
    uv run fontsim.py glyph "Baskerville" g -k 10
    uv run fontsim.py proportions "Futura Medium" -k 10 [--features xh_ratio,width_n]
"""

import argparse
import collections
import ctypes
import difflib
import hashlib
import tempfile
import json
import math
import os
import re
import sqlite3
import sys
import time
import unicodedata
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import freetype
from freetype.ft_structs import FT_BBox
import numpy as np
from scipy import ndimage
from fontTools.pens.basePen import BasePen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.ttLib import TTCollection, TTFont

DB_PATH = Path(os.environ.get("FONTSIM_DB", Path(__file__).parent / ".ian" / "library.db"))
DEFAULT_DIRS = ["/System/Library/Fonts", "/Library/Fonts", "~/Library/Fonts"]
FONT_EXTS = {".ttf", ".otf", ".ttc", ".otc"}

GLYPH_PX = 48       # side of the normalised glyph bitmap stored for shape search
GLYPHS = "agRQe3&ykGMAESNJxdq0127,"
REQUIRED = "xHno"
PANOSE_FIELDS = ["bFamilyType", "bSerifStyle", "bWeight", "bProportion", "bContrast",
                 "bStrokeVariation", "bArmStyle", "bLetterForm", "bMidline", "bXHeight"]

# Stored and searchable with --features, but left out of the default vector.
EXTRA_FEATURES = [
    # confusability: overlap (0..1) of the pair rendered in a shared frame and
    # blurred as at small sizes; 1 = indistinguishable
    "conf_Il", "conf_l1", "conf_I1", "conf_O0", "conf_rn_m", "conf_cl_d",
    "confusion",    # worst of the pairs above
    "l_tail",       # how far the l's foot reaches right of the stem vs left, in stems (>~0.8 = tail)
    "I_serif",      # log2(I foot width / stem); >~0.5 = I has bars
    "pixel",        # share of the o's outline that is axis-aligned straight lines (1 = pixel font)
    "stress",       # angle of the o's stress axis, degrees from vertical (+ = leans back);
                    # meaningless on monoline faces, hence stress_x/stress_y in the default
    # single-letter details designers ask for by name
    "zero_mark",    # 1 = the zero has a slash or dot through its centre
    "apex_A",       # width of A's ink just below its top / H stem (pointed ~0, flat-cut ~1)
    "J_desc",       # how far J drops below the baseline / cap height
    "fig_height",   # default figures 0 1 2: 0 = x-height (oldstyle), 1 = cap height (lining)
    "conf_comma",   # comma vs period overlap as for the confusable pairs (1 = alike)
    # drawn width without the spacing: width_n/width_o are advances, so they move with sidebearings
    "ink_n",        # ink width of n / x-height (= width_n - 2 * space_n)
    "ink_o",        # ink width of o / x-height (= width_o - 2 * space_o)
    "advance_no_em", "stem_em",  # derived for equal point size, never part of the default distance
]

# Proportion features, all dimensionless. Order matters: it's the vector layout.
FEATURES = [
    "xh_ratio",     # x-height / cap height
    "asc_ratio",    # ascender (h) / cap height
    "desc_ratio",   # descender (p) / cap height
    "cap_x_frac",   # cap height / em  (how big the type sits on the body)
    "width_n",      # advance of n / x-height
    "width_o",      # advance of o / x-height
    "width_H",      # advance of H / cap height
    "width_O",      # advance of O / cap height
    "stem",         # mean vertical stem of n, i, l / x-height  (weight)
    "stem_H",       # vertical stem of H / cap height
    "round_stem",   # o side thickness / n stem (rounds are drawn heavier on purpose)
    "contrast",     # log2(thick / thin) around the o, measured perpendicular to the outline
    "contrast_H",   # log2(H vertical stem / crossbar thickness)
    "stress_x",     # stress as a vector weighted by modulation: amp*cos(2*angle) ...
    "stress_y",     # ... and amp*sin(2*angle). Fades to (0, 0) for monoline faces
    "stress_fit",   # how well thickness follows a broad-nib cos2 curve (1 = perfectly)
    "overshoot",    # mean o overshoot above x-height and below baseline / x-height
    "aperture",     # share of x-height where c and e are open on the right
    "space_n",      # mean sidebearing of n / x-height
    "space_o",      # mean sidebearing of o / x-height
    # spacing as white area (HT Letterspacer) and rhythm (Kinetikern)
    "white",        # mean effective white per side over n o a e s d h / x-height
    "white_n",      # effective white per side of n / x-height
    "white_o",      # effective white per side of o / x-height
    "counter_n",    # inner counter width of n / x-height
    "rhythm",       # gap between two n's (white L + R) / n counter: tight < 1 < loose
    # letter structure (PANOSE-style), used for vocabulary like "slab", "two-storey g"
    "storey_a",     # 1 or 2
    "storey_g",     # 1 or 2 (enclosed counters in g)
    "serif_foot",   # log2(H foot width / stem); ~0 for sans
    "serif_height", # height where the H's serif rejoins the stem / cap height
    "serif_tip",    # thickness at the serif tip / stem (hairline ~0.2, slab ~1)
    "serif_bracket",# 0 = square step (slab, Didone), 1 = fully bracketed
    "terminal",     # angle of the c/C upper terminal cut, degrees from horizontal
    "bar_H",        # centre of H crossbar / cap height
    "bar_A",        # centre of A crossbar / cap height
    "bar_e",        # centre of e crossbar / x-height (sets the eye size)
]


# ---------------------------------------------------------------- rendering

def unpack_vec(blob):
    """Stored zlib'd uint8 ink coverage -> mean-centred unit vector for cosine similarity."""
    v = np.frombuffer(zlib.decompress(blob), dtype=np.uint8).astype(np.float32) / 255.0
    v -= v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


# ------------------------------------------------------------- measurement

def _bernstein(degree, steps):
    t = np.arange(1, steps + 1)[:, None] / steps
    k = np.arange(degree + 1)
    binom = np.array([1, 1]) if degree == 1 else np.array([1, 2, 1]) if degree == 2 else np.array([1, 3, 3, 1])
    return binom * t**k * (1 - t)**(degree - k)


class FlattenPen(BasePen):
    """Collect outlines as line segments (curves subdivided) for intersection tests."""

    STEPS = 16
    QUAD = _bernstein(2, STEPS)
    CUBIC = _bernstein(3, STEPS)

    def __init__(self, glyphset):
        super().__init__(glyphset)
        self.p, self.q, self.straight = [], [], []
        self.pts = None

    def _moveTo(self, pt):
        self._closePath()
        self.pts, self.flags = [np.array([pt], float)], []
        self.start = self.cur = pt

    def _lineTo(self, pt):
        self.pts.append(np.array([pt], float))
        self.flags.append(np.ones(1, bool))  # straight in the source outline
        self.cur = pt

    def _curveToOne(self, p1, p2, p3):
        self.pts.append(self.CUBIC @ np.array([self.cur, p1, p2, p3], float))
        self.flags.append(np.zeros(self.STEPS, bool))
        self.cur = p3

    def _qCurveToOne(self, p1, p2):
        self.pts.append(self.QUAD @ np.array([self.cur, p1, p2], float))
        self.flags.append(np.zeros(self.STEPS, bool))
        self.cur = p2

    def _closePath(self):
        if self.pts is None:
            return
        if self.cur != self.start:
            self._lineTo(self.start)
        if self.flags:
            pts = np.concatenate(self.pts)
            self.p.append(pts[:-1])
            self.q.append(pts[1:])
            self.straight.append(np.concatenate(self.flags))
        self.pts = None

    _endPath = _closePath


def fill_rows(rows, cols, row, c0, c1):
    """Boolean grid with [c0, c1) set on each given row (runs may overlap)."""
    diff = np.zeros((rows, cols + 1), np.int32)
    np.add.at(diff, (row, c0), 1)
    np.add.at(diff, (row, c1), -1)
    return np.cumsum(diff[:, :cols], 1) > 0


class Glyph:
    """Outline of one glyph in font units, with exact bounds and a scan-line probe."""

    def __init__(self, p, q, straight, bounds, advance):
        self.p, self.q, self.straight = p, q, straight
        self.xmin, self.ymin, self.xmax, self.ymax = bounds
        self.advance = advance
        self._rows = {}  # (axis, coords bytes) -> runs

    @classmethod
    def from_fonttools(cls, glyphset, name):
        """Slower pure-Python loader, used when FreeType can't read a face."""
        g = glyphset[name]
        rec = RecordingPen()
        g.draw(rec)  # decoding the outline is the slow part, so do it once
        bp = BoundsPen(glyphset)
        rec.replay(bp)
        if bp.bounds is None:
            raise ValueError(f"empty glyph {name}")
        fp = FlattenPen(glyphset)
        rec.replay(fp)
        fp._closePath()
        if not fp.p:
            raise ValueError(f"empty glyph {name}")
        return cls(np.concatenate(fp.p), np.concatenate(fp.q), np.concatenate(fp.straight),
                   bp.bounds, g.width)

    def raster(self, rows=96):
        """Fill the outline on a square-pixel grid (non-zero winding), bottom row first."""
        px = (self.ymax - self.ymin) / rows
        cols = max(int(np.ceil((self.xmax - self.xmin) / px)), 1)
        r, a, b = self.hruns(raster_rows(self, rows))
        c0 = np.clip(np.round((a - self.xmin) / px), 0, cols).astype(int)
        c1 = np.clip(np.round((b - self.xmin) / px), 0, cols).astype(int)
        return fill_rows(rows, cols, r, c0, c1)

    @property
    def cx(self):
        return (self.xmin + self.xmax) / 2

    @property
    def cy(self):
        return (self.ymin + self.ymax) / 2

    def scan_many(self, origins, directions, chunk=200_000):
        """Filled intervals along many lines origin + t*direction at once.

        Returns arrays (line, t0, t1) sorted by line, then t0. Uses the
        non-zero winding rule, so overlapping contours (common in variable
        fonts) count as one filled area.
        """
        o = np.atleast_2d(np.asarray(origins, float))
        d = np.atleast_2d(np.asarray(directions, float))
        d = np.broadcast_to(d / np.linalg.norm(d, axis=1, keepdims=True), o.shape)
        n = np.stack([-d[:, 1], d[:, 0]], 1)
        on = (o * n).sum(1)
        step = max(chunk // len(self.p), 1)
        li, t, wind = [], [], []
        for s in range(0, len(o), step):  # bound memory: lines x segments
            sp = n[s:s + step] @ self.p.T - on[s:s + step, None]
            sq = n[s:s + step] @ self.q.T - on[s:s + step, None]
            line, seg = np.nonzero((sp <= 0) != (sq <= 0))
            a, b = sp[line, seg], sq[line, seg]
            line = line + s
            pts = self.p[seg] + (self.q[seg] - self.p[seg]) * (a / (a - b))[:, None]
            li.append(line)
            t.append(((pts - o[line]) * d[line]).sum(1))
            wind.append(np.where(b > a, 1, -1))
        return self._runs(np.concatenate(li), np.concatenate(t), np.concatenate(wind))

    @staticmethod
    def _runs(li, t, wind):
        """Crossings (line, t, ±1) -> filled runs (line, t0, t1) by non-zero winding."""
        order = np.lexsort((t, li))
        li, t, wind = li[order], t[order], wind[order]
        after = np.cumsum(wind)
        before = after - wind
        first = np.flatnonzero(np.r_[True, li[1:] != li[:-1]]) if len(li) else np.zeros(0, int)
        base = np.repeat(before[first], np.diff(np.r_[first, len(li)]))
        before, after = before - base, after - base  # winding restarts on each line
        starts = np.flatnonzero((before == 0) & (after != 0))
        ends = np.flatnonzero((before != 0) & (after == 0))
        t0 = t[starts[np.searchsorted(starts, ends) - 1]]
        return li[ends], t0, t[ends]

    def scan(self, origin, direction):
        """Filled intervals [(t0, t1), ...] along the line origin + t*direction."""
        _, t0, t1 = self.scan_many([origin], [direction])
        return list(zip(t0.tolist(), t1.tolist()))

    def hruns(self, ys):
        """Filled runs on horizontal lines at heights ys: arrays (row, x0, x1).

        Cached: probes and confusable pairs scan the same heights repeatedly,
        and measure() computes all of a face's probes up front in one batch.
        """
        return self._cached("h", ys)

    def vruns(self, xs):
        """Filled runs on vertical lines at xs: arrays (row, y0, y1)."""
        return self._cached("v", xs)

    def _cached(self, axis, coords):
        coords = np.asarray(coords, float)
        key = (axis, coords.tobytes())
        if key not in self._rows:
            self._rows[key] = axis_runs([(self, axis, coords)])[0]
        return self._rows[key]

    def hscans(self, ys):
        """hscan for each of ys, as a list of run lists."""
        return _split_runs(self.hruns(ys), len(ys))

    def vscans(self, xs):
        return _split_runs(self.vruns(xs), len(xs))

    def hscan(self, y):
        return self.hscans([y])[0]

    def vscan(self, x):
        return self.vscans([x])[0]


def _split_runs(runs, n):
    r, a, b = runs
    cuts = np.searchsorted(r, np.arange(1, n))
    return [list(zip(x0.tolist(), x1.tolist()))
            for x0, x1 in zip(np.split(a, cuts), np.split(b, cuts))]


def axis_runs(requests):
    """Filled runs for many (glyph, axis, coords) scan requests in one pass.

    Axis "h" scans horizontal lines at heights `coords` (runs in x), "v"
    vertical lines at x = coords (runs in y). Returns [(row, t0, t1)] per
    request. Each segment finds the lines it crosses by binary search; every
    request is shifted into its own coordinate band so one sorted array serves
    all of them, and the crossing arithmetic uses the unshifted values.
    """
    out = [None] * len(requests)
    for axis in "hv":
        ks = [k for k, r in enumerate(requests) if r[1] == axis]
        if not ks:
            continue
        u, w = (1, 0) if axis == "h" else (0, 1)
        coords = [np.asarray(requests[k][2], float) for k in ks]
        gls = [requests[k][0] for k in ks]
        C = np.concatenate(coords)
        PU = np.concatenate([gl.p[:, u] for gl in gls])
        QU = np.concatenate([gl.q[:, u] for gl in gls])
        PW = np.concatenate([gl.p[:, w] for gl in gls])
        QW = np.concatenate([gl.q[:, w] for gl in gls])
        nl = np.array([len(c) for c in coords])
        ns = np.array([len(gl.p) for gl in gls])
        lo_all = min(C.min(initial=0), PU.min(), QU.min())
        band = 2 * (max(C.max(initial=0), PU.max(), QU.max()) - lo_all) + 1
        shift_l = np.repeat(np.arange(len(ks)) * band, nl)
        shift_s = np.repeat(np.arange(len(ks)) * band, ns)
        order = np.argsort(C + shift_l, kind="stable")
        sc = (C + shift_l)[order]
        # horizontal lines hit y in [lo, hi); vertical x in (lo, hi], matching
        # the sign tests of the general scan
        side = "left" if axis == "h" else "right"
        i0 = np.searchsorted(sc, np.minimum(PU, QU) + shift_s, side)
        i1 = np.searchsorted(sc, np.maximum(PU, QU) + shift_s, side)
        count = i1 - i0
        seg = np.repeat(np.arange(len(PU)), count)
        within = np.arange(len(seg)) - np.repeat(np.cumsum(count) - count, count)
        line = order[np.repeat(i0, count) + within]
        c = C[line]
        a, b = PU[seg] - c, QU[seg] - c
        t = PW[seg] + (QW[seg] - PW[seg]) * (a / (a - b))
        line, t0, t1 = Glyph._runs(line, t, np.where(b > a, 1, -1))
        off = np.cumsum(nl) - nl
        lo, hi = np.searchsorted(line, off), np.searchsorted(line, off + nl)
        for j, k in enumerate(ks):
            s = slice(lo[j], hi[j])
            out[k] = (line[s] - off[j], t0[s], t1[s])
    return out


def prefetch(requests):
    """Compute and cache the runs for many (glyph, axis, coords) at once."""
    todo, seen = [], set()
    for gl, axis, coords in requests:
        coords = np.asarray(coords, float)
        key = (axis, coords.tobytes())
        if key not in gl._rows and (id(gl), key) not in seen:
            seen.add((id(gl), key))
            todo.append((gl, axis, coords))
    if todo:
        for (gl, axis, coords), runs in zip(todo, axis_runs(todo)):
            gl._rows[(axis, coords.tobytes())] = runs


# Probe positions. measure() prefetches these, so every probe must build its
# coordinates through the same function to hit the cache.

def raster_rows(gl, rows=96):
    return gl.ymin + (np.arange(rows) + 0.5) * ((gl.ymax - gl.ymin) / rows)


def white_rows(xh, rows=60):
    return (np.arange(rows) + 0.5) * (xh / rows)


def frame_rows(cap, px_per_cap=40, lo=-0.35, hi=1.15):
    rows = int(round((hi - lo) * px_per_cap))
    return (lo * px_per_cap + np.arange(rows) + 0.5) * (cap / px_per_cap)


def open_rows(xh):
    return np.linspace(0.1 * xh, 0.9 * xh, 33)


def serif_rows(H, cap):
    """(heights tracking the stem, heights through the foot) for serif_profile."""
    return (cap * np.array([0.2, 0.25, 0.3, 0.35, 0.4]),
            H.ymin + np.linspace(cap * 0.005, cap * 0.3, 80))


def tail_rows(xh):
    return np.linspace(xh * 0.01, xh * 0.25, 12)


def storey_cols(gl, fracs):
    return gl.xmin + np.array(fracs) * (gl.xmax - gl.xmin)


def vector_rows(gl, oversample=4):
    side = max(gl.xmax - gl.xmin, gl.ymax - gl.ymin)
    n = GLYPH_PX * oversample
    return gl.cy - side / 2 + (np.arange(n) + 0.5) * (side / n)


# --------------------------------------------------------- outline loading

FT_FLAGS = freetype.FT_LOAD_NO_HINTING | freetype.FT_LOAD_NO_BITMAP
STEP_IDX = np.arange(FlattenPen.STEPS)
FT_POS = ctypes.sizeof(ctypes.c_long)  # FreeType coordinates are C longs


def flatten_outline(pts, tags, ends):
    """FreeType outline arrays -> flattened segments, all contours at once.

    Returns (p, q, straight, contour of each segment), segments in the order
    a pen would draw them: each contour from its first on-curve point.
    """
    ends = ends.astype(np.int64)
    lens = np.diff(ends, prepend=-1)
    cid = np.repeat(np.arange(len(lens)), lens)
    if (lens <= 1).any():  # a lone point draws nothing
        ok = (lens > 1)[cid]
        pts, tags, cid = pts[ok], tags[ok], cid[ok]
    P = pts
    on = (tags & 1).astype(bool)
    conic = ~on & ((tags & 2) == 0)
    lens = np.bincount(cid, minlength=len(lens))
    starts = np.cumsum(lens) - lens
    if conic.any():
        nxt = np.arange(1, len(P) + 1)
        used = lens > 0
        nxt[(starts + lens - 1)[used]] = starts[used]
        mid = conic & conic[nxt]  # two conic controls in a row imply an on-point between
        if mid.any():
            i = np.flatnonzero(mid)
            P = np.insert(P, i + 1, (P[i] + P[nxt[i]]) / 2, axis=0)
            on = np.insert(on, i + 1, True)
            cid = np.insert(cid, i + 1, cid[i])
            lens = np.bincount(cid, minlength=len(lens))
            starts = np.cumsum(lens) - lens
    idx = np.flatnonzero(on)  # each on-point starts a segment
    sc = cid[idx]
    if not np.array_equal(np.unique(sc), np.flatnonzero(lens)):
        raise ValueError("contour without on-curve points")
    rel = idx - starts[sc]
    first = np.empty(len(sc), bool)
    first[0] = True
    np.not_equal(sc[1:], sc[:-1], out=first[1:])
    last = np.empty_like(first)
    last[:-1] = first[1:]
    last[-1] = True
    nrel = np.empty_like(rel)
    nrel[:-1] = rel[1:]
    nrel[last] = rel[first] + lens[sc[last]]  # wrap to the contour's first on-point
    gap = nrel - rel
    if gap.max() > 3:
        raise ValueError("unexpected run of control points")
    base, L = starts[sc], lens[sc]
    line = gap == 1
    count = np.where(line, 1, FlattenPen.STEPS)
    pos = np.cumsum(count) - count
    out = np.empty((pos[-1] + count[-1], 2))
    out[pos[line]] = P[base[line] + (rel[line] + 1) % L[line]]
    for g, M in ((2, FlattenPen.QUAD), (3, FlattenPen.CUBIC)):
        s = np.flatnonzero(gap == g)
        if len(s):  # control points of every curve of this degree, wrapped within contours
            ctrl = P[base[s, None] + (rel[s, None] + np.arange(g + 1)) % L[s, None]]
            out[pos[s, None] + STEP_IDX] = M @ ctrl
    out_c = np.repeat(sc, count)
    prev = np.arange(-1, len(out) - 1)  # each point's predecessor; contours close on themselves
    cfirst = pos[first]
    prev[cfirst] = np.r_[cfirst[1:], len(out)] - 1
    return out[prev], out, np.repeat(line, count), out_c


def load_glyphs(tt, path, index, chars):
    """{char: Glyph or the exception} for chars, read by FreeType in one batch.

    Unhinted outlines at ppem = unitsPerEm, so coordinates are font units
    (FreeType rounds fractional CFF coordinates to whole units); FreeType gives
    exact bounds. Raw FreeType calls on the glyph slot, and one array copy per
    face, keep the Python <-> C crossings to a few per glyph.
    """
    cmap, hmtx, rev = tt.getBestCmap(), tt["hmtx"].metrics, tt.getReverseGlyphMap()
    face = freetype.Face(str(path), index=index)
    face.set_char_size(tt["head"].unitsPerEm * 64)
    fh = face._FT_Face
    ol = fh.contents.glyph.contents.outline  # live view of the slot's outline
    olref, bb = ctypes.byref(ol), FT_BBox()
    bbref = ctypes.byref(bb)
    out, P, T, E, npts, ncon, meta = {}, [], [], [], [], [], []
    for c in chars:
        name = cmap.get(ord(c))
        if name is None:
            out[c] = KeyError(ord(c))
            continue
        err = freetype.raw.FT_Load_Glyph(fh, rev[name], FT_FLAGS)
        n, nc = ol.n_points, ol.n_contours
        if err or n == 0 or nc == 0:
            out[c] = ValueError(f"FreeType error {err} on {name}" if err else f"empty glyph {name}")
            continue
        if freetype.raw.FT_Outline_Get_BBox(olref, bbref):
            out[c] = ValueError(f"no bounds for {name}")
            continue
        P.append(ctypes.string_at(ol.points, FT_POS * 2 * n))
        T.append(ctypes.string_at(ol.tags, n))
        E.append(ctypes.string_at(ol.contours, 2 * nc))
        npts.append(n)
        ncon.append(nc)
        meta.append((c, name, (bb.xMin / 64, bb.yMin / 64, bb.xMax / 64, bb.yMax / 64)))
    if not meta:
        return out
    pts = np.frombuffer(b"".join(P), np.int64 if FT_POS == 8 else np.int32).reshape(-1, 2) / 64.0
    tags = np.frombuffer(b"".join(T), np.uint8)
    ends = np.frombuffer(b"".join(E), np.int16).astype(np.int64)
    ends += np.repeat(np.cumsum(npts) - npts, ncon)  # contour ends index the joined points
    p, q, straight, contour = flatten_outline(pts, tags, ends)
    glyph_of = np.repeat(np.arange(len(meta)), ncon)[contour]
    cuts = np.searchsorted(glyph_of, np.arange(1, len(meta)))
    for (c, name, bounds), Pp, Q, S in zip(meta, np.split(p, cuts), np.split(q, cuts),
                                           np.split(straight, cuts)):
        out[c] = Glyph(Pp, Q, S, bounds, hmtx[name][0]) if len(Pp) else ValueError(f"empty glyph {name}")
    return out


# every glyph measure() and glyph_vectors() use, loaded in one FreeType batch
PRELOAD = "".join(dict.fromkeys("xHnilhpoOAeIl1O0rmcdCagsd.,J27" + GLYPHS))


def first_run(runs):
    if not runs:
        raise ValueError("scan missed")
    return runs[0][1] - runs[0][0]


def bowl_profile(o, limit=2000):
    """Stroke thickness around a round glyph, measured perpendicular to its outline.

    Every flattened outline segment casts a line along its normal; the filled
    run that starts (or ends) at the segment is the local stroke thickness.
    Returns (position angle in degrees around the centre, thickness, weight).
    Angle 0 = the sides of the bowl.
    """
    seg = o.q - o.p
    length = np.hypot(seg[:, 0], seg[:, 1])
    keep = length > 1e-6
    # rough/textured outlines can have 100k segments, and every normal line is
    # tested against every segment: sample evenly, at most `limit` lines
    keep = np.flatnonzero(keep)[::max(1, -(-keep.sum() // limit))]
    mid, seg, weight = ((o.p + o.q) / 2)[keep], seg[keep], length[keep]
    line, t0, t1 = o.scan_many(mid, np.stack([-seg[:, 1], seg[:, 0]], 1))
    # runs are along t from the point itself; take the shortest run touching t=0
    touch = (t0 - 1 <= 0) & (0 <= t1 + 1)
    thick = np.full(len(mid), np.nan)
    np.fmin.at(thick, line[touch], (t1 - t0)[touch])
    ok = np.isfinite(thick)
    if ok.sum() < 12:
        raise ValueError("too few bowl samples")
    angles = np.degrees(np.arctan2(mid[ok, 1] - o.cy, mid[ok, 0] - o.cx)) % 180
    return angles, thick[ok], weight[ok]


def fit_stress(angles, thick, weight):
    """Weighted fit thick ~ c + a*cos2θ + b*sin2θ.

    Returns (stress angle in degrees, r² of the fit, amplitude k/c). The thick
    strokes sit in direction phi, so the thin axis is at phi + 90 and stress = phi.
    Amplitude is the relative thickness modulation: 0 for a monoline o.
    """
    r = np.radians(angles) * 2
    A = np.stack([np.ones_like(r), np.cos(r), np.sin(r)], 1)
    sw = np.sqrt(weight)
    coef, *_ = np.linalg.lstsq(A * sw[:, None], thick * sw, rcond=None)
    pred = A @ coef
    mean = np.average(thick, weights=weight)
    ss_tot = np.sum(weight * (thick - mean) ** 2)
    r2 = 1 - np.sum(weight * (thick - pred) ** 2) / ss_tot if ss_tot > 0 else 0.0
    amp = float(np.hypot(coef[1], coef[2]) / coef[0]) if coef[0] > 0 else 0.0
    return float(np.degrees(np.arctan2(coef[2], coef[1])) / 2), float(r2), amp


STRESS_MIN_FIT = 0.01  # below this r² the o has no measurable thick/thin, and its stress angle is solver noise


def stress_angle(phi, r2):
    """The stress angle in [-90, 90): ±90 are one axis, so fold them to one value; missing when there's no stress."""
    if not r2 >= STRESS_MIN_FIT:
        raise ValueError("no measurable stress")
    a = ((phi + 90) % 180) - 90
    return -90.0 if a >= 89.995 else a  # stored to 4 figures that is 90, the same axis as -90


def wquantile(x, w, q):
    return float(np.quantile(x, q, weights=w, method="inverted_cdf"))


def counters(gl):
    """Number of enclosed white areas (holes) in a glyph."""
    grid = np.pad(gl.raster(), 1)
    labels, n = ndimage.label(~grid)
    border = set(np.unique(np.concatenate(
        [labels[0], labels[-1], labels[:, 0], labels[:, -1]])))
    # ignore specks smaller than a few pixels (outline noise)
    sizes = ndimage.sum(np.ones_like(labels), labels, range(1, n + 1))
    return sum(1 for i, sz in enumerate(sizes, 1) if i not in border and sz >= 6)


STOREY_A, STOREY_G = (0.35, 0.42, 0.5), (0.4, 0.5, 0.6)  # scan positions across the width


def storey_a(a):
    """2 if the a has a hook over its bowl (two-storey), else 1.

    Vertical scans through the middle-left of the glyph cross three strokes on
    a two-storey a (hook, top of bowl, bottom of bowl) and two on a one-storey a.
    """
    w = a.xmax - a.xmin
    hits = [len(r) for r in a.vscans(storey_cols(a, STOREY_A))]
    return 2 if max(hits) >= 3 else 1


def storey_g(gl):
    """2 for a two-storey (binocular) g, else 1.

    Two enclosed counters is decisive; an open lower loop (Baskerville) still
    shows as four or more strokes on a vertical scan through the middle.
    """
    if counters(gl) >= 2:
        return 2
    w = gl.xmax - gl.xmin
    hits = [len(r) for r in gl.vscans(storey_cols(gl, STOREY_G))]
    return 2 if max(hits) >= 4 else 1


def side_white(gl, xh, slant, depth=0.15, rows=60):
    """HT Letterspacer effective white width (left, right), in font units.

    Over the x-height band, take the outermost ink per row (deslanted for
    italics), measure its indent from the zone extreme, cap the indent at
    `depth` x-heights, and let white open no faster than 45° (open counters
    count as closed). Effective white = sidebearing in the zone + mean indent.
    """
    step = xh / rows
    ys = white_rows(xh, rows)
    r, a, b = gl.hruns(ys)
    if not len(r):
        raise ValueError("no ink in x-height band")
    shift = (ys - xh / 2) * np.tan(slant)
    left, right = np.full(rows, np.nan), np.full(rows, np.nan)
    np.fmin.at(left, r, a)  # outermost ink per row
    np.fmax.at(right, r, b)
    left, right = left - shift, right - shift
    cap = depth * xh
    out = []
    for sb, indent in [(np.nanmin(left), left - np.nanmin(left)),
                       (gl.advance - np.nanmax(right), np.nanmax(right) - right)]:
        indent = np.where(np.isfinite(indent), np.minimum(indent, cap), cap)
        for i in range(1, rows):  # 45° rule, upwards then downwards
            indent[i] = min(indent[i], indent[i - 1] + step)
        for i in range(rows - 2, -1, -1):
            indent[i] = min(indent[i], indent[i + 1] + step)
        out.append(sb + float(indent.mean()))
    return tuple(out)


def pixel_share(gl):
    """Share of outline length made of horizontal or vertical source lines."""
    d = gl.q - gl.p
    length = np.hypot(d[:, 0], d[:, 1])
    axis = gl.straight & ((np.abs(d[:, 0]) < 1e-6) | (np.abs(d[:, 1]) < 1e-6))
    return float(length[axis].sum() / length.sum()) if length.sum() else 0.0


APEX_DEPTH = 0.02  # how far below the A's top the apex is scanned / cap height
CONFUSABLES = {"conf_Il": ("I", "l"), "conf_l1": ("l", "1"), "conf_I1": ("I", "1"),
               "conf_O0": ("O", "0"), "conf_rn_m": ("rn", "m"), "conf_cl_d": ("cl", "d")}


def frame_raster(glyphs, width, cap, px_per_cap=40, lo=-0.35, hi=1.15):
    """Rasterise a run of glyphs in a shared frame.

    Baseline and scale are fixed by cap height (no per-glyph cropping or
    rescaling, unlike glyph_vector), and the run is centred in `width` font
    units by its total advance, the way it sits in text.
    """
    px = cap / px_per_cap
    ys = frame_rows(cap, px_per_cap, lo, hi)
    rows = len(ys)
    cols = int(np.ceil(width / px))
    x = (width - sum(g.advance for g in glyphs)) / 2
    rr, c0, c1 = [], [], []
    for gl in glyphs:
        r, a, b = gl.hruns(ys)
        rr.append(r)
        c0.append(np.clip(np.round((a + x) / px), 0, cols).astype(int))
        c1.append(np.clip(np.round((b + x) / px), 0, cols).astype(int))
        x += gl.advance
    rr, c0, c1 = np.concatenate(rr), np.concatenate(c0), np.concatenate(c1)
    return fill_rows(rows, cols, rr, c0, c1).astype(np.float32)


def confusability(get, a, b, cap, blur=1.5):
    """Fuzzy overlap of strings a and b after a small-size blur: 1 = identical."""
    ga, gb = [get(c) for c in a], [get(c) for c in b]
    width = max(sum(g.advance for g in ga), sum(g.advance for g in gb))
    A = ndimage.gaussian_filter(frame_raster(ga, width, cap), blur)
    B = ndimage.gaussian_filter(frame_raster(gb, width, cap), blur)
    return float(np.minimum(A, B).sum() / max(np.maximum(A, B).sum(), 1e-9))


def tail_and_bars(l, I, xh, cap):
    """(l_tail, I_serif): asymmetry of the l's foot in stems; log2 of I's foot/stem."""
    stem = l.hscan(xh * 0.6)
    if not stem:
        raise ValueError("no l stem")
    sl, sr = stem[0]
    w = sr - sl
    lefts, rights = [], []
    for row in l.hscans(tail_rows(xh)):
        runs = [r for r in row if r[1] > sl - 3 * w and r[0] < sr + 3 * w]
        if runs:
            lefts.append(runs[0][0])
            rights.append(runs[-1][1])
    if not lefts:
        raise ValueError("no l foot")
    tail = ((max(rights) - sr) - (sl - min(lefts))) / w
    mid = I.hscan(cap / 2)
    foot = I.hscan(cap * 0.02)
    if not mid or not foot:
        raise ValueError("no I")
    bars = np.log2(max(b - a for a, b in foot) / max(b - a for a, b in mid))
    return float(tail), float(bars)


def run_at(runs, x):
    """The run containing x, or None."""
    for a, b in runs:
        if a <= x <= b:
            return a, b
    return None


def serif_profile(H, cap):
    """PANOSE-style serif measurements on the foot of the H's left stem.

    (PANOSE uses I, but some sans serifs give I bars to tell it from l.)
    Returns (foot ratio, serif height / cap, tip thickness / stem, bracketing).
    Sans: foot ratio ~1 and the other three are 0.
    """
    # track the left stem's centre between serif and crossbar, so italics work;
    # heavy faces have low, thick crossbars, so drop heights where the first
    # run is much wider than the stem (the scan hit the crossbar)
    hs, ys = serif_rows(H, cap)
    first = H.hscans(hs)
    if not first[2]:
        raise ValueError("no H stem")
    wstem = first[2][0][1] - first[2][0][0]
    keep = [(y, sum(r[0]) / 2) for y, r in zip(hs, first)
            if r and abs((r[0][1] - r[0][0]) - wstem) < 0.25 * wstem]
    y1, c1 = keep[0] if keep else (hs[2], sum(first[2][0]) / 2)
    slope = np.polyfit(*zip(*keep), 1)[0] if len(keep) >= 2 else 0.0

    def stem_x(y):
        return c1 + slope * (y - y1)

    # start at the glyph's own bottom: pixel fonts can sit above the baseline
    rows = H.hscans(ys)
    widths = []
    for y, runs in zip(ys, rows):
        r = run_at(runs, stem_x(y))
        widths.append(r[1] - r[0] if r else np.nan)
    widths = np.array(widths)
    low = widths[ys < H.ymin + cap * 0.08]
    if not np.isfinite(low).any():
        raise ValueError("no H foot")
    i_foot = int(np.nanargmax(low))
    foot = low[i_foot]
    foot_ratio = foot / wstem
    if foot_ratio < 1.15:
        return foot_ratio, 0.0, 0.0, 0.0
    # where the foot narrows back to the stem: top of the serif + bracket
    back = np.flatnonzero(widths <= wstem * 1.05)
    back = back[back > i_foot]
    ser_tall = ys[back[0]] if len(back) else ys[-1]
    # thickness at the left tip of the serif: probe inside the overhang (left of the stem),
    # and count only the part of the bottom run below the serif's top, so short or flared
    # feet can't read the whole stem height as the tip (Laila read 8.4 stems)
    left = run_at(rows[i_foot], stem_x(ys[i_foot]))[0]
    overhang = (stem_x(ys[i_foot]) - wstem / 2) - left
    tip_runs = H.vscan(left + max(min(0.03 * foot, 0.5 * overhang), 0.01 * foot))
    tip_runs = [r for r in tip_runs if r[0] < ser_tall]  # cupped serifs lift off the baseline at the tip
    tip = min(tip_runs[0][1], ser_tall) - max(tip_runs[0][0], 0) if tip_runs else 0.0
    tip = max(tip, 0.0)
    bracket = float(np.clip((ser_tall - tip) / ser_tall, 0, 1)) if ser_tall > 0 else 0.0
    return foot_ratio, ser_tall / cap, tip / wstem, bracket


def terminal_angle(gl, stem):
    """Angle of the cut ending the upper terminal of c/C, degrees from horizontal.

    0 = horizontal cut (Helvetica), 90 = vertical (e.g. Frutiger-like); PANOSE
    'arm style'. Looks for a straight source line, about a stroke long, at the
    upper-right of the glyph.
    """
    mid = (gl.p + gl.q) / 2
    d = gl.q - gl.p
    length = np.hypot(d[:, 0], d[:, 1])
    ok = (gl.straight & (mid[:, 0] > gl.cx) & (mid[:, 1] > gl.cy)
          & (length > 0.4 * stem) & (length < 3 * stem))
    if not ok.any():
        raise ValueError("no straight terminal cut")
    i = np.flatnonzero(ok)[np.argmax(mid[ok, 0])]  # rightmost candidate
    return float(np.degrees(np.arctan2(abs(d[i, 1]), abs(d[i, 0]))))


def bar_height(gl, top, x=None):
    """Centre height of the horizontal bar crossed by a vertical scan, / top.

    Ignores runs touching the top or bottom of the glyph (bowls, apex, feet).
    """
    runs = gl.vscan(gl.cx if x is None else x)
    inner = [(a, b) for a, b in runs
             if a > gl.ymin + 0.05 * top and b < gl.ymax - 0.05 * top]
    if not inner:
        raise ValueError("no bar")
    a, b = inner[0]
    return (a + b) / 2 / top


def openness(g, xh):
    """Fraction of x-height rows where the glyph has no stroke right of centre."""
    r, _, b = g.hruns(open_rows(xh))
    closed = np.zeros(33, bool)
    closed[r[b >= g.cx]] = True
    return float(1 - closed.mean())


def glyph_getter(tt, path=None, index=0):
    """g(char) -> Glyph for a face, loading each outline once (errors cached too).

    With the font's path, outlines come from FreeType in one batch (PRELOAD);
    without it, or if FreeType fails on the face, from fontTools one by one.
    """
    cache = {}
    use_ft = path is not None

    def g(c):
        nonlocal use_ft
        if c not in cache and use_ft:
            try:
                cache.update(load_glyphs(tt, path, index, PRELOAD if not cache else c))
            except Exception:
                use_ft = False
        if c not in cache:
            try:
                cache[c] = Glyph.from_fonttools(tt.getGlyphSet(), tt.getBestCmap()[ord(c)])
            except Exception as e:
                cache[c] = e
        if isinstance(cache[c], Exception):
            raise cache[c]
        return cache[c]
    return g


def measure(tt, g=None):
    """Proportion features for one face, measured on its outlines.

    A feature that can't be measured is stored as NaN and its reason recorded
    under "_missing", so one odd glyph doesn't drop the whole face.
    """
    g = g or glyph_getter(tt)
    upm = tt["head"].unitsPerEm

    xh, cap = g("x").ymax, g("H").ymax
    if xh <= 0 or cap <= 0:
        raise ValueError("bad vertical metrics")

    # every scan the probes below will make, computed in one batch
    plan = [("nil", "h", lambda gl: [xh / 2]), ("o", "h", lambda gl: [gl.cy]),
            ("H", "h", lambda gl: [cap / 4]), ("HAe", "v", lambda gl: [gl.cx]),
            ("noaesdh", "h", lambda gl: white_rows(xh)),
            ("H", "h", lambda gl: serif_rows(gl, cap)[0]), ("H", "h", lambda gl: serif_rows(gl, cap)[1]),
            ("ce", "h", lambda gl: open_rows(xh)),
            ("l", "h", lambda gl: [xh * 0.6]), ("l", "h", lambda gl: tail_rows(xh)),
            ("I", "h", lambda gl: [cap / 2]), ("I", "h", lambda gl: [cap * 0.02]),
            ("".join({c: 0 for a, b in CONFUSABLES.values() for c in a + b}), "h",
             lambda gl: frame_rows(cap)),
            ("g", "h", raster_rows), ("a", "v", lambda gl: storey_cols(gl, STOREY_A)),
            ("g", "v", lambda gl: storey_cols(gl, STOREY_G)),
            ("0", "h", lambda gl: [gl.cy]), ("0", "v", lambda gl: [gl.cx]),
            ("A", "h", lambda gl: [gl.ymax - cap * APEX_DEPTH]), (".,", "h", lambda gl: frame_rows(cap))]
    requests = []
    for chars, axis, coords in plan:
        for c in chars:
            try:
                requests.append((g(c), axis, coords(g(c))))
            except Exception:
                pass  # the probe will report the missing glyph itself
    prefetch(requests)

    def side(gl):
        return (gl.xmin + gl.advance - gl.xmax) / 2

    def stem():
        return float(np.mean([first_run(g(c).hscan(xh / 2)) for c in "nil"]))

    def stem_H():
        return first_run(g("H").hscan(cap / 4))  # below the crossbar

    def crossbar():
        # vertical scan through the middle of H: the run that isn't a whole stem
        bar = [b - a for a, b in g("H").vscan(g("H").cx) if b - a < cap * 0.9]
        if not bar:
            raise ValueError("can't find H crossbar")
        return bar[0]

    profile = {}

    def bowl():
        if not profile:
            profile["v"] = bowl_profile(g("o"))
        return profile["v"]

    def contrast():
        ang, th, w = bowl()
        return np.log2(wquantile(th, w, 0.95) / max(wquantile(th, w, 0.05), 1e-3))

    def round_stem():
        o = g("o")
        return first_run(o.hscan(o.cy)) / first_run(g("n").hscan(xh / 2))

    angle = tt["post"].italicAngle if "post" in tt else 0.0
    slant = np.radians(-angle) if abs(angle) > 0.5 else 0.0

    def white(c):
        key = "white_" + c
        if key not in profile:
            gl = g(c)
            profile[key] = sum(side_white(gl, xh, slant)) / 2
        return profile[key]

    def white_all():
        vals = []
        for c in "noaesdh":
            try:
                vals.append(white(c))
            except Exception:
                pass
        if len(vals) < 4:
            raise ValueError("too few glyphs for spacing")
        return float(np.mean(vals))

    def counter_n():
        runs = g("n").hscan(xh / 2)
        if len(runs) < 2:
            raise ValueError("no n counter")
        return runs[1][0] - runs[0][1]

    def conf(a, b):
        return confusability(g, a, b, cap)

    def tb():
        if "tb" not in profile:
            profile["tb"] = tail_and_bars(g("l"), g("I"), xh, cap)
        return profile["tb"]

    def confusion():
        vals = [feats_so_far[k] for k in CONFUSABLES if np.isfinite(feats_so_far.get(k, np.nan))]
        if not vals:
            raise ValueError("no confusable pairs measured")
        return max(vals)

    def overshoot():
        o = g("o")
        return ((o.ymax - xh) + (0 - o.ymin)) / 2 / xh

    def stress_vec():
        phi, _, amp = fit_stress(*bowl())
        r = np.radians(2 * phi)
        return amp * np.cos(r), amp * np.sin(r)

    def serif():
        if "serif" not in profile:
            profile["serif"] = serif_profile(g("H"), cap)
        return profile["serif"]

    def terminal():
        n_stem = first_run(g("n").hscan(xh / 2))
        angles = []
        for c in "cC":
            try:
                angles.append(terminal_angle(g(c), n_stem))
            except Exception:
                pass
        if not angles:
            raise ValueError("no straight terminal cut")
        return float(np.mean(angles))

    def zero_mark():
        z = g("0")
        return float(len(z.hscan(z.cy)) >= 3 or len(z.vscan(z.cx)) >= 3)

    def apex_A():
        A = g("A")
        runs = A.hscan(A.ymax - cap * APEX_DEPTH)
        if not runs:
            raise ValueError("no A apex")
        return (runs[-1][1] - runs[0][0]) / stem_H()

    def fig_height():
        tops = [g(c).ymax for c in "012"]
        return (float(np.median(tops)) - xh) / (cap - xh)

    measures = {
        "xh_ratio": lambda: xh / cap,
        "asc_ratio": lambda: g("h").ymax / cap,
        "desc_ratio": lambda: -g("p").ymin / cap,
        "cap_x_frac": lambda: cap / upm,
        "width_n": lambda: g("n").advance / xh,
        "width_o": lambda: g("o").advance / xh,
        "width_H": lambda: g("H").advance / cap,
        "width_O": lambda: g("O").advance / cap,
        "ink_n": lambda: (g("n").xmax - g("n").xmin) / xh,
        "ink_o": lambda: (g("o").xmax - g("o").xmin) / xh,
        "stem": lambda: stem() / xh,
        "stem_H": lambda: stem_H() / cap,
        "round_stem": round_stem,
        "contrast": contrast,
        "contrast_H": lambda: np.log2(stem_H() / crossbar()),
        "stress": lambda: stress_angle(*fit_stress(*bowl())[:2]),
        "stress_x": lambda: stress_vec()[0],
        "stress_y": lambda: stress_vec()[1],
        "stress_fit": lambda: fit_stress(*bowl())[1],
        "overshoot": overshoot,
        "aperture": lambda: (openness(g("c"), xh) + openness(g("e"), xh)) / 2,
        "space_n": lambda: side(g("n")) / xh,
        "space_o": lambda: side(g("o")) / xh,
        "white": lambda: white_all() / xh,
        "white_n": lambda: white("n") / xh,
        "white_o": lambda: white("o") / xh,
        "counter_n": lambda: counter_n() / xh,
        "rhythm": lambda: 2 * white("n") / counter_n(),
        "pixel": lambda: pixel_share(g("o")),
        **{k: (lambda a=a, b=b: conf(a, b)) for k, (a, b) in CONFUSABLES.items()},
        "confusion": confusion,
        "l_tail": lambda: tb()[0],
        "I_serif": lambda: tb()[1],
        "storey_a": lambda: storey_a(g("a")),
        "storey_g": lambda: storey_g(g("g")),
        "serif_foot": lambda: np.log2(serif()[0]),
        "serif_height": lambda: serif()[1],
        "serif_tip": lambda: serif()[2],
        "serif_bracket": lambda: serif()[3],
        "terminal": terminal,
        "bar_H": lambda: bar_height(g("H"), cap),
        "bar_A": lambda: bar_height(g("A"), cap),
        "bar_e": lambda: bar_height(g("e"), xh),
        "zero_mark": zero_mark,
        "apex_A": apex_A,
        "J_desc": lambda: -g("J").ymin / cap,
        "fig_height": fig_height,
        "conf_comma": lambda: conf(",", "."),
    }
    feats, missing = {}, {}
    feats_so_far = feats
    for name, fn in measures.items():
        try:
            v = float(fn())
            if not np.isfinite(v):
                raise ValueError("not finite")
            feats[name] = v
        except Exception as e:
            feats[name] = float("nan")
            missing[name] = str(e) or type(e).__name__
    if missing:
        feats["_missing"] = missing
    return feats


def glyph_vector(gl, oversample=4):
    """Ink coverage of a glyph, scaled into a GLYPH_PX square keeping aspect.

    The outline is centred in a square the size of its longer side, sampled at
    pixel centres on an oversampled grid and box-averaged; returns zlib'd uint8 bytes.
    """
    side = max(gl.xmax - gl.xmin, gl.ymax - gl.ymin)
    n = GLYPH_PX * oversample
    px = side / n
    x0 = gl.cx - side / 2
    r, a, b = gl.hruns(vector_rows(gl, oversample))
    c0 = np.clip(np.round((a - x0) / px), 0, n).astype(int)
    c1 = np.clip(np.round((b - x0) / px), 0, n).astype(int)
    grid = fill_rows(n, n, r, c0, c1)[::-1]  # top row first, as stored before
    cov = grid.reshape(GLYPH_PX, oversample, GLYPH_PX, oversample).mean((1, 3))
    # mostly empty background, so zlib shrinks it ~11x, losslessly
    return zlib.compress(np.round(cov * 255).astype(np.uint8).tobytes(), 6)


def glyph_vectors(g):
    """Coverage bitmaps of the shape-search glyphs; g(char) -> Glyph."""
    vecs, gls = {}, []
    for c in GLYPHS:
        try:
            gls.append(g(c))
        except Exception:
            pass
    prefetch([(gl, "h", vector_rows(gl)) for gl in gls])
    for c in GLYPHS:
        try:
            vecs[c] = glyph_vector(g(c))
        except Exception:
            pass  # missing glyph: no vector, rather than a .notdef box
    return vecs


def _assigned(lo, hi):
    return frozenset(c for c in range(lo, hi + 1) if unicodedata.category(chr(c)) != "Cn")


BLOCKS = {name: _assigned(lo, hi) for name, (lo, hi) in {
    "basic_latin": (0x20, 0x7E),
    "latin1": (0xA0, 0xFF),
    "latin_ext_a": (0x100, 0x17F),        # most European languages
    "latin_ext_b": (0x180, 0x24F),
    "latin_ext_additional": (0x1E00, 0x1EFF),  # Vietnamese, Welsh
    "greek_block": (0x370, 0x3FF),
    "cyrillic_block": (0x400, 0x4FF),
    "hebrew": (0x590, 0x5FF),
    "arabic": (0x600, 0x6FF),
    "devanagari": (0x900, 0x97F),
    "thai": (0xE00, 0xE7F),
    "kana": (0x3040, 0x30FF),
    "cjk": (0x4E00, 0x9FFF),
    "hangul": (0xAC00, 0xD7A3),
    "punctuation": (0x2000, 0x206F),
    "currency": (0x20A0, 0x20CF),
    "arrows": (0x2190, 0x21FF),
    "box_drawing": (0x2500, 0x257F),
    "math_operators": (0x2200, 0x22FF),
    "ipa": (0x250, 0x2AF),                # IPA Extensions (phonetic)
    "greek_polytonic": (0x1F00, 0x1FFF),  # Greek Extended: classical/polytonic Greek
    "technical": (0x2300, 0x23FF),        # Miscellaneous Technical
    "emoji": (0x1F600, 0x1F64F),          # Emoticons
}.items()}

# Language-level sets: a whole Unicode block is the wrong yardstick for Greek and
# Cyrillic, which include many archaic and minority-language letters.
BLOCKS.update({
    "greek": frozenset(range(0x391, 0x3AA)) - {0x3A2} | frozenset(range(0x3B1, 0x3CA))
             | frozenset(map(ord, "ΆΈΉΊΌΎΏάέήίόύώϊϋΐΰ")),
    "cyrillic": frozenset(range(0x410, 0x450)) | {0x401, 0x451},  # Russian
    "cyrillic_ext": frozenset(map(ord, "ЂЃЄЅІЇЈЉЊЋЌЎЏђѓєѕіїјљњћќўџҐґ")),  # Ukrainian, Serbian, ...
    "hawaiian": frozenset(map(ord, "ʻĀĒĪŌŪāēīōū")),  # macrons and ʻokina (U+02BB)
    "vietnamese": frozenset(map(ord,
        "ĂÂĐÊÔƠƯăâđêôơưẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼẾỀỂỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪỬỮỰỲỴỶỸ"
        "ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ")),
})


def capabilities(tt):
    """What the font can do, from its tables: coverage, OpenType features, axes."""
    cps = set(tt.getBestCmap() or {})
    caps = {
        "codepoints": len(cps),
        "blocks": {k: round(len(cps & v) / len(v), 3) for k, v in BLOCKS.items() if cps & v},
    }
    for tag in ("GSUB", "GPOS"):
        try:
            fl = tt[tag].table.FeatureList
            caps[tag.lower()] = sorted({r.FeatureTag for r in fl.FeatureRecord}) if fl else []
        except Exception:
            caps[tag.lower()] = []
    caps["kerning"] = "kern" in caps["gpos"] or "kern" in tt
    if "fvar" in tt:
        fvar = tt["fvar"]
        caps["axes"] = [{"tag": a.axisTag, "min": a.minValue, "default": a.defaultValue,
                         "max": a.maxValue} for a in fvar.axes]
        caps["instances"] = len(fvar.instances)
    else:
        caps["axes"] = []

    # monospace: Latin advances that should differ are all equal
    try:
        hmtx, cmap = tt["hmtx"], tt.getBestCmap()
        adv = {hmtx[cmap[ord(c)]][0] for c in "ilmWM0." if ord(c) in cmap}
        caps["monospace"] = len(adv) == 1
    except Exception:
        caps["monospace"] = bool(getattr(tt.get("post"), "isFixedPitch", 0))

    # licence, from the name table (description 13, URL 14)
    text = " ".join(str(r) for r in tt["name"].names if r.nameID in (13, 14)).lower()
    if "open font license" in text or "ofl" in text or "openfontlicense" in text:
        lic = "ofl"
    elif "apache" in text:
        lic = "apache"
    elif "ubuntu font licen" in text:
        lic = "ufl"
    elif "gpl" in text or "gnu general public" in text:
        lic = "gpl"
    elif text.strip():
        lic = "other"
    else:
        lic = "unknown"
    caps["license"] = lic
    caps["free"] = lic in ("ofl", "apache", "ufl", "gpl")

    # TrueType hinting programs (matter for crisp small sizes on Windows)
    caps["hinted"] = "glyf" in tt and ("fpgm" in tt or "prep" in tt)
    return caps


def name_of(tt):
    n = tt["name"]
    fam = n.getBestFamilyName() or "?"
    full = n.getBestFullName() or fam
    sub = n.getBestSubFamilyName() or ""
    return fam, full, sub


def iter_faces(path):
    """Yield (index, TTFont) for each face in a file."""
    if path.suffix.lower() in {".ttc", ".otc"}:
        for i, tt in enumerate(TTCollection(path, lazy=True).fonts):
            yield i, tt
    else:
        yield 0, TTFont(path, lazy=True)


# --------------------------------------------------------------------- db

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    # 16 KB pages hold seven 2.3 KB glyph rows; the 4 KB default holds one
    db.execute("pragma page_size = 16384")  # no effect once the file exists
    db.execute("""create table if not exists fonts (
        id integer primary key, path text, face_index int,
        family text, full_name text, style text,
        weight int, italic_angle real, features text, panose text, caps text,
        unique(path, face_index))""")
    db.execute("""create table if not exists glyphs (
        font_id int, glyph text, vec blob, primary key (font_id, glyph))""")
    return db


def face_names(path):
    """[(face index, full name)] for faces with the REQUIRED glyphs, None if unreadable.

    Cheap: reads only the cmap and name tables.
    """
    out = []
    try:
        for idx, tt in iter_faces(path):
            cmap = tt.getBestCmap() or {}
            if all(ord(c) in cmap for c in REQUIRED):
                out.append((idx, name_of(tt)[1]))
    except Exception:
        return None  # index_file reports the error
    return out


def round_features(feats):
    """Features to 4 significant figures for storage; measurement noise is larger."""
    return {k: v if not isinstance(v, float) or not np.isfinite(v) else float(f"{v:.4g}")
            for k, v in feats.items()}


def index_file(job):
    """Measure the given faces of one file. Runs in a worker process."""
    path, indices = job
    rows, errors, t0 = [], [], time.perf_counter()
    try:
        faces = [(i, tt) for i, tt in iter_faces(path) if i in indices]
    except Exception as e:
        return rows, [f"{path.name}: {e}"], time.perf_counter() - t0
    for idx, tt in faces:
        try:
            fam, full, sub = name_of(tt)
            weight = tt["OS/2"].usWeightClass if "OS/2" in tt else 400
            angle = tt["post"].italicAngle if "post" in tt else 0.0
            pn = tt["OS/2"].panose if "OS/2" in tt else None
            panose = ",".join(str(getattr(pn, k)) for k in PANOSE_FIELDS) if pn else ""
            g = glyph_getter(tt, path, idx)
            feats = measure(tt, g)
            caps = capabilities(tt)
            vecs = glyph_vectors(g)
        except Exception as e:
            errors.append(f"{path.name}#{idx}: {e}")
            continue
        rows.append((str(path), idx, fam, full, sub, weight, angle, feats, vecs, panose, caps))
    return rows, errors, time.perf_counter() - t0


MACOS_DIR = Path("/System/Library/Fonts")  # fonts every Mac has (not on-demand downloads)


def font_files(d):
    return [p for p in Path(os.path.expanduser(d)).rglob("*")
            if p.suffix.lower() in FONT_EXTS and not p.name.startswith("._")]


def mark_macos(db, pool):
    """Set caps["macos"] on every face whose name matches a font preinstalled with
    macOS, based on files indexed from the system font directory."""
    if not MACOS_DIR.is_dir():
        return
    files = [Path(p) for (p,) in db.execute("select distinct path from fonts") if Path(p).is_relative_to(MACOS_DIR)]
    if not files:
        return
    names = {full for faces in pool.map(face_names, files, chunksize=16) for _, full in faces or []}
    rows = []
    for fid, full, caps in db.execute("select id, full_name, caps from fonts"):
        c = json.loads(caps or "{}")
        if c.get("macos", False) != (full in names):
            c["macos"] = full in names
            rows.append((json.dumps(c), fid))
    db.executemany("update fonts set caps = ? where id = ?", rows)
    db.commit()
    print(f"macOS: {len(names)} preinstalled faces, {len(rows)} flags changed")


def recaps_file(job):
    """Recompute capabilities() for the given faces of one file (worker process)."""
    path, faces = job
    try:
        want = dict(faces)  # face index -> font id
        return [(json.dumps(capabilities(tt)), want[i]) for i, tt in iter_faces(Path(path)) if i in want]
    except Exception as e:
        print(f"skip {path}: {e}", file=sys.stderr)
        return []


def cmd_recaps(args):
    """Recompute coverage, OpenType features, licence etc. for every indexed face,
    without re-measuring: for when capabilities() or BLOCKS change."""
    db = connect()
    by_file = collections.defaultdict(list)
    for fid, path, idx in db.execute("select id, path, face_index from fonts"):
        by_file[path].append((idx, fid))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1,8)) as pool:
        n = 0
        for rows in pool.map(recaps_file, list(by_file.items()), chunksize=16):
            db.executemany("update fonts set caps = ? where id = ?", rows)
            n += len(rows)
        db.commit()
        print(f"capabilities recomputed for {n} faces in {time.perf_counter() - t0:.0f}s")
        mark_macos(db, pool)


def cmd_index(args):
    dirs = args.dirs or DEFAULT_DIRS
    # Duplicates (same full name) keep the first copy written, so order matters:
    # folders in the order given, then .otf before .ttf/.ttc, then by path.
    ext_rank = {".otf": 0, ".ttf": 1, ".otc": 2, ".ttc": 3}
    files = []
    for d in dirs:
        files += sorted(font_files(d), key=lambda p: (ext_rank[p.suffix.lower()], str(p)))
    db = connect()
    seen = {r[0] for r in db.execute("select full_name from fonts")}
    done = {r[0] for r in db.execute("select distinct path from fonts")}
    files = [p for p in files if str(p) not in done]

    ok = dupes = 0
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1,8)) as pool:
        # read names first, so each duplicate is measured once: the first copy in
        # the priority order above wins (map() yields in submission order)
        jobs = []
        for path, faces in zip(files, pool.map(face_names, files, chunksize=16)):
            keep = set()
            for idx, full in faces or []:
                if full in seen:
                    dupes += 1
                else:
                    seen.add(full)
                    keep.add(idx)
            if keep or faces is None:  # unreadable: let index_file report why
                jobs.append((path, keep))
        seen = {r[0] for r in db.execute("select full_name from fonts")}
        print(f"{len(files)} files, {len(jobs)} with new faces ({dupes} duplicate faces skipped)"
              f" [names read in {time.perf_counter() - t0:.0f}s]", flush=True)
        files = jobs
        slow = []
        for n, (rows, errors, secs) in enumerate(pool.map(index_file, jobs, chunksize=4), 1):
            slow.append((secs, jobs[n - 1][0]))
            for e in errors:
                print(f"skip {e}", file=sys.stderr)
            for path, idx, fam, full, sub, weight, angle, feats, vecs, panose, caps in rows:
                if full in seen:  # name pass and measure pass disagree (shouldn't happen)
                    continue
                seen.add(full)
                cur = db.execute(
                    """insert or ignore into fonts (path, face_index, family, full_name,
                       style, weight, italic_angle, features, panose, caps)
                       values (?,?,?,?,?,?,?,?,?,?) returning id""",
                    (path, idx, fam, full, sub, weight, angle, json.dumps(round_features(feats)), panose,
                     json.dumps(caps)),
                )
                row = cur.fetchone()
                if row is None:
                    continue
                db.executemany(
                    "insert or replace into glyphs values (?,?,?)",
                    [(row[0], g, v) for g, v in vecs.items()],
                )
                ok += 1
            if n % 500 == 0:
                db.commit()
                print(f"  {n}/{len(files)} files, {ok} faces"
                      f" [{time.perf_counter() - t0:.0f}s]", flush=True)
        mark_macos(db, pool)
    db.commit()
    print(f"indexed {ok} new faces ({dupes} duplicates skipped) in"
          f" {time.perf_counter() - t0:.0f}s, db: {DB_PATH}")
    if slow:
        print("slowest files: " + ", ".join(
            f"{p.name} {s:.0f}s" for s, p in sorted(slow, key=lambda x: -x[0])[:5]))


# ----------------------------------------------------------------- search

def load_fonts(db):
    rows = db.execute(
        "select id, full_name, family, style, italic_angle, features from fonts").fetchall()
    faces = [
        {"id": r[0], "name": r[1], "family": r[2], "style": r[3],
         "italic": bool(r[4]) or bool(re.search(r"(?<!old )italic|oblique|slant", f"{r[1]} {r[3]}", re.I)),
         "features": json.loads(r[5])}
        for r in rows
    ]
    for face in faces:
        face["features"].update(fixed_size_features(face["features"]))
    return faces


_NAME_INDEX = {}  # id(fonts) -> (fonts, len, names, faces by family): built once per library, not per lookup


def _name_index(fonts):
    hit = _NAME_INDEX.get(id(fonts))
    if hit is None or hit[0] is not fonts or hit[1] != len(fonts):
        fams = collections.defaultdict(list)
        for f in fonts:
            fams[f["family"].lower()].append(f)
        hit = (fonts, len(fonts), {f["name"].lower(): f for f in fonts}, fams)
        _NAME_INDEX[id(fonts)] = hit
    return hit[2], hit[3]


def close_names(fonts, q, n):
    """Apply the same character-overlap bound as SequenceMatcher.quick_ratio in bulk."""
    names, _ = _name_index(fonts)
    hit = _NAME_INDEX[id(fonts)]
    if len(hit) == 4:
        keys = list(names)
        size = np.array(list(map(len, keys)), np.int32)
        counts = {}
        for i, key in enumerate(keys):
            for c, m in collections.Counter(key).items():
                if c not in counts:
                    counts[c] = np.zeros(len(keys), np.int32)
                counts[c][i] = m
        hit = _NAME_INDEX[id(fonts)] = (*hit, keys, size, counts)
    keys, size, counts = hit[4:]
    overlap = np.zeros(len(keys), np.int32)
    for c, m in collections.Counter(q).items():
        if c in counts:
            overlap += np.minimum(counts[c], m)
    candidates = np.flatnonzero(10 * overlap >= 3 * (size + len(q)))
    return difflib.get_close_matches(q, (keys[i] for i in candidates), n=n, cutoff=0.6)


def resolve(fonts, query):
    names, fams = _name_index(fonts)
    q = query.lower()
    if q in names:
        return names[q]
    # a family name: its upright face nearest Regular
    fam = fams.get(q, [])
    if fam:
        return min(fam, key=lambda f: (f["italic"], abs((f.get("weight_class") or 400) - 400), len(f["name"])))
    starts = [f for n, f in names.items() if n.startswith(q)]
    if starts:  # e.g. "Sabon Next": its upright face nearest Regular
        return min(starts, key=lambda f: (f.get("italic", False), abs((f.get("weight_class") or 400) - 400),
                                          len(f["name"])))
    close = close_names(fonts, q, 5)
    if not close:
        raise LookupError(f"no font matching {query!r}")
    if len(close) > 1 and difflib.SequenceMatcher(None, q, close[0]).ratio() < 0.85:
        raise LookupError(f"no exact match for {query!r}; did you mean: "
                          + ", ".join(names[c]["name"] for c in close))
    return names[close[0]]


def resolve_refs(fonts, names, notes):
    """Faces for a `like` list. With several names, a name that isn't in the
    library, or only matches loosely, is skipped with a note, so a list of
    close relatives of a missing font still works; with one name, the closest
    match is used (and noted). Raises only if nothing usable is left."""
    found = []
    for q in names:
        try:
            f = resolve(fonts, q)
        except LookupError:
            notes.append(f"{q!r} is not in the library; skipped")
            continue
        found.append((q, f, resolve_note(q, f)))
    exact = [(q, f, n) for q, f, n in found if n is None]
    if exact and len(exact) < len(found):
        notes += [f"{q!r} only matches {f['name']!r} loosely; skipped" for q, f, n in found if n]
        found = exact
    else:
        notes += [n for _, _, n in found if n]
    if names and not found:
        raise LookupError(f"none of {names} is in the library; try find_font_names, "
                          "or name well-known close relatives that might be")
    return [f for _, f, _ in found]


def resolve_note(query, f):
    """A warning when `query` named no face or family exactly, so a caller can't
    silently get e.g. Calluna Sans for "Calluna"; None for an exact match."""
    if query.lower() in (f["name"].lower(), f["family"].lower()):
        return None
    # the same family under foundry/edition suffixes: "Univers" = "Univers LT Pro"
    if name_root(query) == family_root(f):
        return None
    return (f"{query!r} is not a face or family in the library; using the closest name, "
            f"{f['name']!r}. Check it is the same design before relying on it.")


NOISE = re.compile(
    r"\b(trial|unlicensed|test|variable|var|vf|std|pro|lt|mt|web|beta|v\d+)\b"
)


def name_root(name):
    """family_root() for a bare name."""
    words = NOISE.sub(" ", re.sub(r"[^\w\s]", " ", name.lower())).split()
    return "".join(words[:2]) or name.lower()


def family_root(f):
    """Collapse variants (Mono, Greek, Trial, Variable...) to a superfamily key."""
    if "_root" not in f:
        f["_root"] = name_root(f["family"])
    return f["_root"]


def show(ref, results):
    print(f"reference: {ref['name']}")
    for score, f in results:
        print(f"  {score:6.3f}  {f['name']}")


def cmd_glyph(args):
    db = connect()
    fonts = load_fonts(db)
    by_id = {f["id"]: f for f in fonts}
    ref = resolve(fonts, args.font)
    try:
        sims = glyph_similarity(db, ref["id"], args.glyph)
    except LookupError as e:
        sys.exit(f"{ref['name']}: {e}")
    scored = sorted(((s, by_id[fid]) for fid, s in sims.items() if fid != ref["id"]),
                    key=lambda x: -x[0])
    show(ref, top_k(scored, ref, args))


def cmd_proportions(args):
    db = connect()
    fonts = load_fonts(db)
    ref = resolve(fonts, args.font)
    feats = args.features.split(",") if args.features else FEATURES
    unknown = set(feats) - set(FEATURES) - set(EXTRA_FEATURES)
    if unknown:
        sys.exit(f"unknown features {unknown}; choose from {FEATURES}")
    lost = [k for k in feats if not np.isfinite(ref["features"].get(k, np.nan))]
    if lost:
        print(f"note: {ref['name']} has no {', '.join(lost)}; matching without")
        feats = [k for k in feats if k not in lost]
    if not feats:
        sys.exit("nothing left to match on")
    X = np.array([[f["features"].get(k, np.nan) for k in feats] for f in fonts], dtype=float)
    # robust z-score: centre on the median, scale by the middle 90% of the
    # library (MAD collapses on tightly clustered features like asc_ratio)
    med = np.nanmedian(X, 0)
    p5, p95 = np.nanpercentile(X, [5, 95], 0)
    Z = np.clip((X - med) / ((p95 - p5) / 3.29 + 1e-9), -4, 4)
    q = Z[fonts.index(ref)]
    # compare on the features both fonts have; need most of them present
    present = np.isfinite(Z)
    need = max(1, int(np.ceil(0.75 * len(feats))))
    sq = np.where(present, (Z - q) ** 2, 0.0)
    d = np.sqrt(sq.sum(1) / np.maximum(present.sum(1), 1))
    d[present.sum(1) < need] = np.inf
    scored = sorted(
        ((float(dist), f) for dist, f in zip(d, fonts) if f["id"] != ref["id"]),
        key=lambda x: x[0],
    )
    show(ref, top_k(scored, ref, args))


def top_k(scored, ref, args):
    """Best k results, one face per family; the reference's family is excluded."""
    out, seen = [], set() if args.same_family else {family_root(ref)}
    for s, f in scored:
        if not args.any_style and f["italic"] != ref["italic"]:
            continue
        key = family_root(f) if not args.same_family else f["name"]
        if key in seen:
            continue
        seen.add(key)
        out.append((s, f))
        if len(out) == args.k:
            break
    return out


def cmd_list(args):
    fonts = load_fonts(connect())
    for f in sorted(fonts, key=lambda f: f["name"]):
        if not args.query or args.query.lower() in f["name"].lower():
            print(f["name"])


def family_summary(db, fonts, ref):
    """Members of the reference's superfamily, their weight range and italics."""
    root = family_root(ref)
    members = [f for f in fonts if family_root(f) == root]
    weights = dict(db.execute(
        f"select id, weight from fonts where id in ({','.join('?' * len(members))})",
        [f["id"] for f in members]).fetchall())
    ws = sorted(set(weights.values()))
    return {"members": len(members),
            "uprights": sum(not f["italic"] for f in members),
            "italics": sum(f["italic"] for f in members),
            "weight_classes": ws}


def cmd_describe(args):
    db = connect()
    fonts = load_fonts(db)
    f = resolve(fonts, args.font)
    print(f["name"])
    missing = f["features"].get("_missing", {})
    for k in FEATURES + EXTRA_FEATURES:
        v = f["features"].get(k, float("nan"))
        print(f"  {k:13s} {v:.3f}" if np.isfinite(v) else f"  {k:13s}   —    ({missing.get(k, 'not measured')})")

    caps = json.loads(db.execute("select caps from fonts where id=?", (f["id"],)).fetchone()[0] or "{}")
    if caps:
        print(f"  codepoints    {caps['codepoints']}")
        full = [k for k, v in caps["blocks"].items() if v >= 0.9]
        part = [f"{k} {v:.0%}" for k, v in caps["blocks"].items() if v < 0.9]
        print(f"  covers        {', '.join(full) or '—'}")
        if part:
            print(f"  partial       {', '.join(part)}")
        print(f"  GSUB          {' '.join(caps['gsub']) or '—'}")
        print(f"  GPOS          {' '.join(caps['gpos']) or '—'}  (kerning: {'yes' if caps['kerning'] else 'no'})")
        if caps["axes"]:
            print("  axes          " + ", ".join(
                f"{a['tag']} {a['min']:g}–{a['max']:g} (default {a['default']:g})" for a in caps["axes"]))
    fam = family_summary(db, fonts, f)
    print(f"  family        {fam['members']} faces ({fam['uprights']} upright, {fam['italics']} italic), "
          f"weight classes {fam['weight_classes'][0]}–{fam['weight_classes'][-1]}")


# ------------------------------------------------------------ find_fonts

LEVELS = {"min": 1, "very_low": 5, "low": 25, "mid": 50, "high": 75, "very_high": 95, "max": 99}
RELATIVE = {"--": -2.0, "-": -1.0, "=": 0.0, "+": 1.0, "++": 2.0}  # scaled units from reference

# Named classes, as filters on the structure features. Thresholds are provisional:
# they come from the PANOSE comparison in validate_panose.py.
CLASSES = {
    "sans": ["serif_foot<=0.2"],
    "serif": ["serif_foot>0.2"],
    "slab": ["serif_foot>0.2", "serif_tip>=0.4", "serif_bracket<=0.25"],
    "hairline_serif": ["serif_foot>0.2", "serif_tip<0.2", "serif_bracket<=0.25"],
    "bracketed_serif": ["serif_foot>0.2", "serif_bracket>=0.5"],
    "one_storey_a": ["storey_a==1"],
    "two_storey_a": ["storey_a==2"],
    "one_storey_g": ["storey_g==1"],
    "two_storey_g": ["storey_g==2"],
    "horizontal_terminals": ["terminal<15"],
    "angled_terminals": ["terminal>=15", "terminal<70"],
    "vertical_terminals": ["terminal>=70"],
    "tailed_l": ["l_tail>=0.8"],
    "serifed_I": ["I_serif>=0.5"],
    "distinct_Il": ["conf_Il<=0.75"],
    "distinct_O0": ["conf_O0<=0.85"],
    "clear_confusables": ["confusion<=0.85"],
    "marked_zero": ["zero_mark==1"],
    "pointed_apex_A": ["apex_A<0.6"],
    "flat_apex_A": ["apex_A>=1"],
    "descending_J": ["J_desc>=0.1"],
    "oldstyle_figures": ["fig_height<0.5"],
    "lining_figures": ["fig_height>=0.8"],
    "distinct_comma": ["conf_comma<=0.45"],
    # Optional local catalogue.
    "google_fonts": ["gf_rank>=1"],
}

REFERENCE_SET = Path(__file__).with_name("reference_set.txt")
CATEGORIES = Path(__file__).with_name("categories.json")
GOOGLE_METADATA = Path(__file__).with_name("data") / "google_fonts_metadata.json"


def google_catalogue(path=GOOGLE_METADATA):
    """{lowercase family name: popularity rank} from the Google Fonts metadata (1 = most used)."""
    if not path.exists():
        return {}
    meta = json.loads(path.read_text())["familyMetadataList"]
    return {m["family"].lower(): m["popularity"] for m in meta}


_REF_NAMES = {}


def reference_names(path=REFERENCE_SET):
    """Exact full names from the reference set file (comments and blanks skipped). Cached until the file changes."""
    if not path.exists():
        return []
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _REF_NAMES:
        _REF_NAMES[key] = [line.strip() for line in path.read_text().splitlines()
                           if line.strip() and not line.lstrip().startswith("#")]
    return list(_REF_NAMES[key])


FILTER_RE = re.compile(r"^\s*(\w+)\s*(<=|>=|==|=|<|>)\s*(\S+)\s*$")


def fixed_size_features(f):
    """Convert normalized measurements to em units, including for existing databases."""
    x = f.get("xh_ratio", np.nan) * f.get("cap_x_frac", np.nan)
    return {"advance_no_em": x * (f.get("width_n", np.nan) + f.get("width_o", np.nan)) / 2,
            "stem_em": x * f.get("stem", np.nan)}


def load_library(db):
    """Every face with features, capabilities and weight class, as columns."""
    rows = db.execute("""select id, full_name, family, style, italic_angle, weight,
                         features, caps, path, face_index from fonts""").fetchall()
    has_pred = db.execute("select 1 from sqlite_master where name='predicted'").fetchone()
    pred = dict(db.execute("select font_id, tags from predicted").fetchall()) if has_pred else {}
    gf = google_catalogue()
    fonts = []
    for fid, name, fam, style, angle, weight, feats, caps, path, face_index in rows:
        f = json.loads(feats)
        f.update(fixed_size_features(f))
        c = json.loads(caps or "{}")
        fonts.append({
            "id": fid, "name": name, "family": fam, "style": style,
            "italic": bool(angle) or bool(re.search(r"(?<!old )italic|oblique|slant", f"{name} {style}", re.I)),
            "features": f, "caps": c, "weight_class": weight, "path": path, "face_index": face_index,
            # construction/mood tags from classify.py (Google's own, or predicted)
            "tags": json.loads(pred.get(fid, "{}")),
            # Google Fonts popularity rank (1 = most used); NaN if not on Google Fonts.
            "gf_rank": gf.get(fam.lower(), np.nan),
        })
    return fonts


_GLYPH_CACHE = collections.OrderedDict()
_GLYPH_LIMIT = 3


def database_generation(path):
    """Changes on DB replacement and on writes, including an uncheckpointed WAL."""
    def stamp(file):
        try:
            st = file.stat()
        except FileNotFoundError:
            return None
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns
    return stamp(path), stamp(Path(str(path) + "-wal"))


def _glyph_file(key):
    root = os.environ.get("FONTSIM_GLYPH_CACHE")
    if not root or root == "off":
        return None
    digest = hashlib.sha256(repr((1, GLYPH_PX, key)).encode()).hexdigest()
    return Path(root).expanduser() / f"glyph-{digest}.npy"


def _persist_glyph(path, data):
    """Atomic local acceleration only. A read-only cache must not prevent a search."""
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            np.save(f, data, allow_pickle=False)
        tmp.replace(path)
        entries = [p for p in path.parent.glob("glyph-*.npy") if re.fullmatch(r"glyph-[0-9a-f]{64}\.npy", p.name)]
        for old in sorted(entries, key=lambda p: p.stat().st_mtime_ns, reverse=True)[_GLYPH_LIMIT:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def glyph_matrix(db, glyph):
    """Key by actual SQLite file and generation. Keep at most three matrices in RAM."""
    filename = db.execute("pragma database_list").fetchone()[2]
    persistent = filename and not db.in_transaction
    if persistent:
        key = (filename, database_generation(Path(filename)), glyph)
        path = _glyph_file(key)
    else:
        key, path = (db, db.total_changes, glyph), None
    if key in _GLYPH_CACHE:
        _GLYPH_CACHE.move_to_end(key)
        return _GLYPH_CACHE[key]

    dtype = np.dtype([("id", "<i8"), ("norm", "<f8"), ("pixels", "u1", (GLYPH_PX ** 2,))])
    data = None
    if path is not None:
        try:
            cached = np.load(path, mmap_mode="r", allow_pickle=False)
            if cached.dtype == dtype and cached.ndim == 1:
                data = cached
                path.touch(exist_ok=True)
        except (OSError, EOFError, ValueError):
            pass
    if data is None:
        rows = db.execute("select font_id, vec from glyphs where glyph=?", (glyph,)).fetchall()
        data = np.empty(len(rows), dtype=dtype)
        for i, (fid, blob) in enumerate(rows):
            data["id"][i] = fid
            data["pixels"][i] = np.frombuffer(zlib.decompress(blob), np.uint8)
        for s in range(0, len(rows), 4096):
            x = data["pixels"][s:s + 4096].astype(np.float64) / 255
            data["norm"][s:s + len(x)] = np.sqrt((x ** 2).sum(1) - x.sum(1) ** 2 / x.shape[1])
        if path is not None and len(rows) and key[1] == database_generation(Path(filename)):
            _persist_glyph(path, data)
    matrix = data["id"], data["pixels"], data["norm"]
    if not db.in_transaction:
        _GLYPH_CACHE[key] = matrix
        while len(_GLYPH_CACHE) > _GLYPH_LIMIT:
            _GLYPH_CACHE.popitem(last=False)
    return matrix


def glyph_similarity(db, font_id, glyph):
    """{font id: cosine similarity of the glyph's centred bitmap to font_id's}."""
    ids, M, norms = glyph_matrix(db, glyph)
    where = np.flatnonzero(ids == font_id)
    if not len(where):
        raise LookupError(f"no indexed {glyph!r} for that font (indexed glyphs: {GLYPHS})")
    q = M[where[0]].astype(np.float32) / 255
    q -= q.mean()
    q /= max(np.linalg.norm(q), 1e-9)
    # q is centred, so q . (v - mean v) = q . v: no need to centre every row
    sims = np.empty(len(ids), dtype=np.float32)
    scratch = np.empty((min(len(ids), 4096), M.shape[1]), dtype=np.float32)
    for s in range(0, len(ids), 4096):
        part = M[s:s + 4096]
        block = scratch[:len(part)]
        block[:] = part
        block /= 255
        np.matmul(block, q, out=sims[s:s + len(part)])
    sims = sims / np.maximum(norms, 1e-9)
    return dict(zip(ids.tolist(), sims.tolist()))


def column(fonts, key):
    """Values of a feature, coverage set or weight class across fonts (NaN if absent)."""
    if key == "variable":
        return np.array([bool(f["caps"].get("axes")) for f in fonts], dtype=float)
    if key == "weight_class":
        return np.array([f["weight_class"] or np.nan for f in fonts], dtype=float)
    if key == "gf_rank":
        return np.array([f["gf_rank"] for f in fonts], dtype=float)
    if key in ("macos", "family_italics"):
        if key == "macos":  # preinstalled with macOS (set at index time)
            return np.array([bool(f["caps"].get("macos")) for f in fonts], dtype=float)
        has = {family_root(f) for f in fonts if f["italic"]}
        return np.array([family_root(f) in has for f in fonts], dtype=float)
    if key == "family_weights":
        return family_weights(fonts)
    if key in BLOCKS:
        return np.array([f["caps"].get("blocks", {}).get(key, 0.0) for f in fonts], dtype=float)
    if key.startswith("mood_"):
        return np.array([f.get("tags", {}).get("mood", {}).get(key[5:], np.nan) for f in fonts], dtype=float)
    if key.startswith("construction_"):
        return np.array([f.get("tags", {}).get("construction", {}).get(key[13:], 0.0)
                         if f.get("tags") else np.nan for f in fonts], dtype=float)
    if key.startswith("script_"):
        return np.array([f.get("tags", {}).get("script", {}).get(key[7:], 0.0) for f in fonts], dtype=float)
    if key in ("family_lightest", "family_heaviest"):
        return family_weight_range(fonts)[key == "family_heaviest"]
    if key in ("ink_n", "ink_o"):  # derived for faces indexed before it was stored
        c = key[-1]
        def ink(ft):
            v = ft.get(key, np.nan)
            v = np.nan if v is None else v
            return v if np.isfinite(v) else ft.get(f"width_{c}", np.nan) - 2 * ft.get(f"space_{c}", np.nan)
        return np.array([ink(f["features"]) for f in fonts], dtype=float)
    if key in FEATURES or key in EXTRA_FEATURES:
        return np.array([f["features"].get(key, np.nan) for f in fonts], dtype=float)
    raise LookupError(f"unknown field {key!r}; use a feature ({', '.join(FEATURES)}), "
                      f"a coverage set ({', '.join(BLOCKS)}), weight_class, gf_rank, macos, "
                      f"family_weights, family_lightest, family_heaviest, family_italics, "
                      f"mood_<mood>, construction_<class> or script_<kind>")


def family_weights(fonts):
    """Per face: how many weights its (super)family offers, counting 100-steps
    of weight_class, and every 100-step inside a variable font's wght range."""
    steps = collections.defaultdict(set)
    for f in fonts:
        w = f.get("weight_class")
        if w:
            steps[family_root(f)].add(round(w / 100))
        for a in f.get("caps", {}).get("axes", []):
            if a["tag"] == "wght":
                steps[family_root(f)].update(range(math.ceil(a["min"] / 100), math.floor(a["max"] / 100) + 1))
    return np.array([len(steps[family_root(f)]) for f in fonts], dtype=float)


def family_weight_range(fonts):
    """Per face: (lightest, heaviest) weight its (super)family reaches, including
    a variable font's wght range. NaN if the family states no weights."""
    low, high = {}, {}
    for f in fonts:
        vals = [f["weight_class"]] if f.get("weight_class") else []
        vals += [v for a in f.get("caps", {}).get("axes", []) if a["tag"] == "wght" for v in (a["min"], a["max"])]
        if vals:
            r = family_root(f)
            low[r] = min(low.get(r, 9999), *vals)
            high[r] = max(high.get(r, 0), *vals)
    return (np.array([low.get(family_root(f), np.nan) for f in fonts], dtype=float),
            np.array([high.get(family_root(f), np.nan) for f in fonts], dtype=float))


def scale_stats(x):
    """Median and robust scale (middle 90% of x), as in proportion search."""
    med = np.nanmedian(x)
    p5, p95 = np.nanpercentile(x, [5, 95])
    return med, (p95 - p5) / 3.29 + 1e-9


CONSTRUCTION_MIN = 0.3  # predicted class probability that counts as a match
SCRIPT_MIN = 0.5  # same, for script kinds (a yes/no prediction per kind)
UNASKED_STEM = 15  # percentile either side of which unrequested weights are penalised
TYPICAL_TEXT = 1.0  # max typicality distance for text=True (scaled units)
HIDDEN = re.compile(r"^\.|lastresort|notdef|^system font|web ?font use|web use only|onlywebuse", re.I)  # OS-internal or web-only stand-ins, never activatable
SUPERFAMILY_MAX = 2  # results sharing a name's first word: Playwrite has 104 families, each a separate drawing
FOUNDRY_WORDS = {"abc", "gt", "pp", "nan", "itc", "hal", "df", "ot", "bc", "rb", "nb", "new", "lw", "mega", "test", "copyright"}  # not a family's name
TRIAL = re.compile(r"\b(trial|trials|demo|unlicensed|test|non-commercial|personal use|beta)\b", re.I)


def typicality(fonts, ref_idx, basis_scale):
    """Distance from each face to its nearest reference face, in scaled units.

    RMS over the proportion features both have. Small = a conventional text
    face; large = display, decorative or unusual. Used to break ties, to keep
    text requests to text faces, and as the "how unusual" value in results.
    """
    X = np.array([[f["features"].get(k, np.nan) for k in TYPICAL_KEYS] for f in fonts], dtype=float)
    return typicality_rows(X, X[ref_idx], np.array([basis_scale(k) for k in TYPICAL_KEYS]))


TYPICAL_KEYS = [k for k in FEATURES if not k.startswith(("storey", "serif_", "terminal", "bar_"))]


def typicality_rows(X, R, scale):
    """typicality() on raw rows over TYPICAL_KEYS: X the faces, R the reference faces (from this library or a basis file)."""
    X, R = X / scale, R / scale
    best = np.full(len(X), np.inf)
    for r in R:
        d = X - r
        ok = np.isfinite(d)
        n = ok.sum(1)
        dist = np.sqrt(np.where(ok, np.clip(d, -4, 4) ** 2, 0).sum(1) / np.maximum(n, 1))
        dist[n < 0.75 * len(TYPICAL_KEYS)] = np.inf
        best = np.minimum(best, dist)
    return best


def category_families(fonts, name):
    """Families with an upright face within the category's limit of a listed face. Numbers only: no reference font files needed."""
    if not CATEGORIES.is_file():
        raise LookupError("No local category template. Use classes or an anchor instead.")
    spec = json.loads(CATEGORIES.read_text())[name]
    keys, s = spec["keys"], np.array(spec["scale"])
    R = np.array([[np.nan if v is None else v for v in r] for r in spec["faces"].values()], float) / s
    X = np.array([[f["features"].get(k, np.nan) for k in keys] for f in fonts], float) / s
    best = np.full(len(fonts), np.inf)
    for r in R:
        d = X - r
        ok = np.isfinite(d)
        n = ok.sum(1)
        dist = np.sqrt(np.where(ok, np.clip(d, -4, 4) ** 2, 0).sum(1) / np.maximum(n, 1))
        dist[n < 0.75 * len(keys)] = np.inf
        best = np.minimum(best, dist)
    upright = np.array([abs(f.get("italic_angle") or 0) <= 1 for f in fonts])
    return {f["family"] for f, b, u in zip(fonts, best, upright) if u and b <= spec["limit"]}


class Index:
    """Everything a query needs from a library, built once: names, families, flags, feature columns, the
    reference set and the statistics that scale and level every feature.

    A query (find_fonts, directions) reads only this. Building it is the only step that walks the face dicts;
    an optional frozen basis can also supply the reference statistics.
    Columns, masks and statistics are filled on first use and kept.
    """

    def __init__(self, fonts, cols=None, basis=None):
        """basis: a dict from load_basis(). With it, scales, levels, percentiles, the weight band and typicality come
        from the frozen statistics of the library the file was written from, not from these faces."""
        self.frozen = basis
        self.fonts = fonts  # build side only: source of lazily built columns and masks
        self.cols = cols if cols is not None else {}  # shared with callers that pass a column cache
        self.n = len(fonts)
        self.by_name = {f["name"]: i for i, f in enumerate(fonts)}
        self.names = np.array([f["name"] for f in fonts])
        self.name_rank = np.unique(self.names, return_inverse=True)[1].ravel()
        self.italic = np.array([f["italic"] for f in fonts])
        self.root = np.array([family_root(f) for f in fonts], dtype=object)
        groups = collections.defaultdict(list)
        for i, f in enumerate(fonts):
            d = f.get("tags", {}).get("drawing")
            if d is not None:
                groups[d].append(i)
        self.drawing = [f.get("tags", {}).get("drawing") for f in fonts]
        self.drawn = groups
        self.hidden = np.array([bool(HIDDEN.search(f["name"])) for f in fonts])
        self.trial = np.array([bool(TRIAL.search(f"{f['name']} {f['family']}")) for f in fonts])
        names = reference_names()
        self.ref_idx = np.array([self.by_name[n] for n in names if n in self.by_name], dtype=int)
        self.ref_absent = [n for n in names if n not in self.by_name]
        self._memo = {}

    def col(self, key):
        if key not in self.cols:
            self.cols[key] = column(self.fonts, key)
        return self.cols[key]

    def memo(self, key, make):
        if key not in self._memo:
            self._memo[key] = make()
        return self._memo[key]

    def flag(self, name):
        """monospace / free / hinted, from the capabilities."""
        return self.memo(("flag", name), lambda: np.array([bool(f["caps"].get(name)) for f in self.fonts]))

    def has_feature(self, tag):
        """OpenType feature tag in GSUB or GPOS."""
        return self.memo(("otf", tag), lambda: np.array([tag in f["caps"].get("gsub", []) or tag in f["caps"].get("gpos", [])
                                                        for f in self.fonts]))

    def variable(self):
        return self.memo(("variable",), lambda: np.array([bool(f["caps"].get("axes")) for f in self.fonts]))

    def has_axis(self, tag):
        return self.memo(("axis", tag), lambda: np.array([any(a["tag"] == tag and a["max"] > a["min"] for a in f["caps"].get("axes", []))
                                                         for f in self.fonts]))

    def category(self, name):
        def make():
            fams = category_families(self.fonts, name)
            return np.array([f["family"] in fams for f in self.fonts])
        return self.memo(("category", name), make)

    def _ref_rows(self, key):
        """A feature's values over the reference faces, or None: from the basis file, else from this library."""
        if self.frozen is not None:
            v = self.frozen["ref"].get(key)
            return None if v is None else np.array([np.nan if a is None else a for a in v], float)
        return self.col(key)[self.ref_idx]

    def _source(self, key, use_ref):
        """The reference rows if they define this feature's basis, else None (the whole library)."""
        if use_ref and not key.startswith(("mood_", "construction_")):
            b = self._ref_rows(key)
            if b is not None and np.isfinite(b).sum() >= 8:
                return b
        return None

    def _lib(self, key):
        """Frozen whole-library statistics of a feature, or None (not frozen, or not in the file: mood/script tags)."""
        return None if self.frozen is None else self.frozen["lib"].get(key)

    def scale(self, key, use_ref):
        """scale_stats(...)[1] of a feature over its basis."""
        def make():
            b, lib = self._source(key, use_ref), self._lib(key)
            if b is None and lib is not None:
                return lib["scale"]
            return scale_stats(b if b is not None else self.col(key))[1]
        return self.memo(("scale", key, use_ref), make)

    def level(self, key, q, use_ref):
        """The value at percentile q of a feature's basis: what a level word or "p75" means."""
        def make():
            b, lib = self._source(key, use_ref), self._lib(key)
            if b is None and lib is not None and float(q).is_integer():
                return lib["pct"][int(q)]  # the table holds nanpercentile at every integer q: exact
            return float(np.nanpercentile(b if b is not None else self.col(key), q))
        return self.memo(("level", key, q, use_ref), make)

    def sorted_basis(self, key, use_ref):
        """Finite basis values, sorted: for reporting a value's percentile. With a basis file and the whole library
        as basis, the 101-point table stands in for the sorted values (percentiles within about 1 point)."""
        def make():
            b, lib = self._source(key, use_ref), self._lib(key)
            if b is None and lib is not None:
                return np.array(lib["pct"], float)
            b = b if b is not None else self.col(key)
            return np.sort(b[np.isfinite(b)])
        return self.memo(("sorted", key, use_ref), make)

    def stem_band(self):
        """(lo, hi, scale) of stem across the library: unasked weights outside lo..hi are penalised."""
        def make():
            if self.frozen is not None:
                return tuple(self.frozen["stem_band"])
            x = self.col("stem")
            lo, hi = np.nanpercentile(x, [UNASKED_STEM, 100 - UNASKED_STEM])
            return lo, hi, scale_stats(x)[1]
        return self.memo(("stem_band",), make)

    def has_ref(self):
        """Whether level words and scales can come from the reference set."""
        return self.frozen is not None or len(self.ref_idx) >= 8

    def typicality(self):
        def make():
            X = np.array([[f["features"].get(k, np.nan) for k in TYPICAL_KEYS] for f in self.fonts], dtype=float)
            R = np.array([self._ref_rows(k) for k in TYPICAL_KEYS], float).T
            return typicality_rows(X, R, np.array([self.scale(k, True) for k in TYPICAL_KEYS]))
        return self.memo(("typicality",), make)


BASIS_KEYS = lambda: list(dict.fromkeys(FEATURES + EXTRA_FEATURES + ["ink_n", "ink_o", "weight_class"] + list(BLOCKS)))


def write_basis(ix, path):
    """Freeze the statistics a query needs from this library: the reference faces' values (63 rows, exact),
    each feature's whole-library scale and its nanpercentile at q = 0..100 (exact for level words and pNN
    filters), and the weight band. Numbers only; NaN written as null so browsers can read it."""
    j = lambda v: None if v is None or not np.isfinite(v) else float(v)
    out = {"version": 1, "faces": ix.n, "reference": [str(n) for n in ix.names[ix.ref_idx]], "ref": {}, "lib": {},
           "stem_band": [j(v) for v in ix.stem_band()], "typical_keys": TYPICAL_KEYS}
    for k in BASIS_KEYS():
        x = ix.col(k)
        out["ref"][k] = [j(v) for v in x[ix.ref_idx]]
        if np.isfinite(x).any():
            out["lib"][k] = {"scale": j(scale_stats(x)[1]), "pct": [j(v) for v in np.nanpercentile(x, np.arange(101))]}
    Path(path).write_text(json.dumps(out, separators=(",", ":")))
    return out


def load_basis(path):
    return json.loads(Path(path).read_text())


def library_index(fonts, cols=None):
    """The Index for a face list, kept in its column cache so every query on the same library shares it."""
    cols = cols if cols is not None else {}
    ix = cols.get("_index")
    if ix is None or ix.fonts is not fonts or ix.n != len(fonts):
        ix = Index(fonts, cols)
        cols["_index"] = ix
    return ix


def find_fonts(db, *, where=(), classes=(), has=(), covers=(), variable=False, axes=(),
               monospace=None, free=None, hinted=None, text=None, include_trials=False,
               targets=None, like=None, features=None, style=None, k=10, same_family=False,
               levels="reference", include_pixel=False, like_glyph=None, fonts=None, cols=None,
               construction=(), script=None, category=None, variants=None, eligible=None):
    """Search the library by filters and targets, optionally relative to a reference.

    variants  a list of target dicts: run the same search once per dict (filters, reference and per-feature
              distances shared) and return a list of results, each as find_fonts(targets=that dict) would.

    where     filters like "xh_ratio>p75", "contrast<1", "weight_class>=600"
    classes   names from CLASSES, e.g. ["sans", "two_storey_g"]
    has       OpenType feature tags that must be present (GSUB or GPOS), e.g. ["tnum"]
    covers    coverage sets that must be ≥95% covered, e.g. ["cyrillic", "latin_ext_a"]
    variable  require a variable font; axes: required axis tags, e.g. ["opsz"]
    targets   {feature: level}; level is a LEVELS word, a number, or with `like`
              a RELATIVE step ("+", "--") from the reference's value
    monospace, free, hinted   True/False to require or exclude; None = don't care
              (free = OFL/Apache/UFL/GPL licence named in the font)
    like      reference font name, or a list of names (their per-feature median
              is used): stay close on `features` (default: all), except for
              features that have their own target
    style     "upright", "italic" or None (with `like`: match the reference)
    levels    "reference": level words, percentiles and scaling come from the
              faces in reference_set.txt (conventional text faces);
              "library": from the whole library
    construction  any of these construction classes (from classify.py, e.g.
              "sans/humanist"): Google's tag, or predicted probability >= CONSTRUCTION_MIN
    script    "any", "handwritten" or "formal": Google's strong tag, or predicted probability >= SCRIPT_MIN
    like_glyph (font name, glyph): rank by how closely that glyph's shape
              matches, e.g. ("Baskerville", "g"); combines with the other terms
              as a third equally weighted group
    fonts, cols    a preloaded load_library() result and a column cache dict,
              so a long-running caller doesn't reload the library per query
    include_pixel  keep pixel fonts (excluded by default)
    include_trials keep trial/demo/unlicensed faces (excluded by default: not licensed for use)
    category  a name from categories.json, e.g. "neogrotesque": whole families with a face near a listed face
    text      True: only conventional text faces (typicality within TYPICAL_TEXT
              of some reference face); False: only unusual/display faces

    Returns a dict with the parsed query, how many faces passed the filters,
    and results with each targeted feature's value and library percentile.
    """
    targets = dict(targets or {})
    fonts = fonts if fonts is not None else load_library(db)
    notes = []
    ix = library_index(fonts, cols)
    cols = ix.cols
    cols["_by_name"] = ix.by_name  # callers (tools.alternatives) read it

    # basis for level words, percentiles and scaling
    ref_idx = None
    if levels == "reference" and ix.frozen is not None:
        ref_idx = "frozen"  # reference statistics come from the basis file
    elif levels == "reference":
        ref_idx = ix.ref_idx
        absent = ix.ref_absent
        if absent:
            notes.append(f"reference set: {len(absent)} names not in this library ({', '.join(absent[:5])}"
                         + ("…" if len(absent) > 5 else "") + ")")
        if len(ref_idx) < 8:
            notes.append("reference set too small here; using the whole library for levels")
            ref_idx = None
    elif levels != "library":
        raise LookupError("levels must be 'reference' or 'library'")

    def scale_of(x, key, which):
        """A feature's scale over its basis: the reference set ("basis"), or for level words the reference set only
        in a text search and the whole library otherwise ("level")."""
        return ix.scale(key, ref_idx is not None and (which == "basis" or text is True))

    # --- filters
    for name in classes:
        if name not in CLASSES:
            raise LookupError(f"unknown class {name!r}; choose from {', '.join(CLASSES)}")
    conds = list(where) + [c for name in classes for c in CLASSES[name]]
    keep = np.ones(len(fonts), dtype=bool)
    if eligible is not None:
        keep &= eligible  # per-request character filter, before grouping and sorting

    col = ix.col

    for cond in conds:
        m = FILTER_RE.match(cond)
        if not m:
            raise LookupError(f"can't parse filter {cond!r}; use e.g. 'contrast<1.5' or 'xh_ratio>p75'")
        key, op, val = m.groups()
        x = col(key)
        lvl_ref = ref_idx is not None and text is True  # level_basis(): the reference set only for text searches
        if re.fullmatch(r"p\d{1,2}", val):
            val = ix.level(key, int(val[1:]), lvl_ref)
        elif val in LEVELS:
            val = ix.level(key, LEVELS[val], lvl_ref)
        else:
            val = float(val)
        with np.errstate(invalid="ignore"):
            keep &= {"<": x < val, "<=": x <= val, ">": x > val, ">=": x >= val,
                     "==": np.isclose(x, val), "=": np.isclose(x, val)}[op]
    for tag in has:
        keep &= ix.has_feature(tag)
    if (construction or script or any(key.startswith("mood_") for key in targets)) and not any(f.get("tags") for f in fonts):
        raise LookupError("Local tags are unavailable. Use structural classes or measured targets instead.")
    if "google_fonts" in classes and not GOOGLE_METADATA.exists():
        raise LookupError("No local Google Fonts metadata. Remove the google_fonts class.")
    if construction:
        with np.errstate(invalid="ignore"):
            keep &= np.any([col(f"construction_{c}") >= CONSTRUCTION_MIN for c in construction], axis=0)
    if script:
        keep &= col(f"script_{script}") >= SCRIPT_MIN
    if category:
        keep &= ix.category(category)
    for c in covers:
        keep &= col(c) >= 0.95
    keep &= ~ix.hidden
    if not include_trials:
        keep &= ~ix.trial
    if not include_pixel:
        px = col("pixel")
        keep &= ~(px >= 0.9)
    typ = None
    if ref_idx is not None:
        typ = ix.typicality()
        if text is not None:
            keep &= (typ <= TYPICAL_TEXT) if text else (typ > TYPICAL_TEXT)
    elif text is not None:
        notes.append("text=… needs the reference set; ignored")
    for flag, want in (("monospace", monospace), ("free", free), ("hinted", hinted)):
        if want is not None:
            keep &= ix.flag(flag) == want
    if variable or axes:
        keep &= ix.variable()
    for tag in axes:
        keep &= ix.has_axis(tag)

    # --- reference
    refs = resolve_refs(fonts, [like] if isinstance(like, str) else list(like or []), notes)
    ref = None
    if refs:
        # several references: aim at their per-feature median
        keys = set(FEATURES) | set(EXTRA_FEATURES)
        med = {k: float(np.nanmedian([r["features"].get(k, np.nan) for r in refs]))
               if any(np.isfinite(r["features"].get(k, np.nan)) for r in refs) else np.nan
               for k in keys}
        ref = {"name": " + ".join(r["name"] for r in refs), "italic": refs[0]["italic"],
               "features": med}
    if ref is not None and style is None:
        style = "italic" if ref["italic"] else "upright"
    if style:
        want = style == "italic"
        keep &= ix.italic == want
    glyph_ref = None
    if like_glyph:
        gname, glyph = like_glyph
        if glyph not in GLYPHS:
            raise LookupError(f"glyph {glyph!r} isn't indexed; choose from {', '.join(GLYPHS)}")
        glyph_ref = resolve(fonts, gname)
        if (n := resolve_note(gname, glyph_ref)):
            notes.append(n)
        if style is None and ref is None:
            style = "italic" if glyph_ref["italic"] else "upright"
            keep &= ix.italic == glyph_ref["italic"]
    if not same_family and (refs or glyph_ref):
        roots = {family_root(r) for r in refs + ([glyph_ref] if glyph_ref else [])}
        keep &= ~np.isin(ix.root, list(roots))

    notes_base, zcache = notes, {}

    def rank(targets):
        """Score, order and pick one face per family for one set of targets. The filters and the reference are
        shared, so several target sets (variants) cost little more than one."""
        notes = list(notes_base)
        # --- scoring: squared scaled distance to each target, plus to the reference
        # (feature, target value, side): side +1 = "at least", -1 = "at most", 0 = "about"
        terms = []
        for feat, level in targets.items():
            x = col(feat)
            if isinstance(level, str) and level in RELATIVE:
                if ref is None:
                    raise LookupError(f"relative target {feat}={level} needs a reference (like=...)")
                rv = float(column([ref], feat)[0])  # column(): derived features too (ink_n)
                if not np.isfinite(rv):
                    notes.append(f"{ref['name']} has no {feat}; ignoring {feat}={level}")
                    continue
                step = RELATIVE[level]
                terms.append((feat, rv + step * scale_of(x, feat, "basis"), int(np.sign(step))))
            elif isinstance(level, str) and level in LEVELS:
                side = int(np.sign(LEVELS[level] - 50))
                terms.append((feat, ix.level(feat, LEVELS[level], ref_idx is not None and text is True), side))
            else:
                terms.append((feat, float(level), 0))
        if ref is not None:
            for feat in (features or FEATURES):
                if feat in targets:
                    continue
                rv = ref["features"].get(feat, np.nan)
                if np.isfinite(rv):
                    terms.append((feat, rv, 0))

        idx = np.flatnonzero(keep)
        gsim = None
        if glyph_ref is not None:
            sims = glyph_similarity(db, glyph_ref["id"], like_glyph[1])
            gsim = np.array([sims.get(f["id"], np.nan) for f in fonts])
        if terms or gsim is not None:
            # explicit targets and the reference are two groups that weigh the same,
            # so "like X but more contrast" isn't drowned by X's other features
            groups = [[t for t in terms if t[0] in targets], [t for t in terms if t[0] not in targets]]
            score = np.zeros(len(idx))
            for group in groups:
                if not group:
                    continue
                sq = np.zeros(len(idx))
                n = np.zeros(len(idx))
                for feat, t, side in group:
                    zk = (feat, t)
                    if zk not in zcache:  # same feature and target in every variant: compute once
                        x = col(feat)
                        zcache[zk] = np.clip((x[idx] - t) / scale_of(x, feat, "level"), -4, 4)
                    z = zcache[zk]
                    if side:  # one-sided: overshooting in the asked direction is free
                        z = np.where(np.sign(z) == side, 0.0, z)
                    ok = np.isfinite(z)
                    sq += np.where(ok, z, 0.0) ** 2  # same sums as adding only where finite (x + 0.0 == x)
                    n += ok
                need = max(1, int(np.ceil(0.75 * len(group))))
                score += np.where(n >= need, sq / np.maximum(n, 1), np.inf)
            if gsim is not None:
                # shape distance, scaled like a feature: 1 - cosine over the library spread
                d = 1 - gsim
                z = d[idx] / scale_stats(d)[1]
                score += np.where(np.isfinite(z), np.clip(z, 0, 4) ** 2, np.inf)
            score = np.sqrt(score)
        else:
            score = np.zeros(len(idx))
        # the thinnest cut of a family is also its narrowest: an extreme weight nobody asked
        # for has to lose to a usable cut of the same family
        if (terms or where) and text is not True and not like and "stem" not in targets \
                and not any("stem" in str(c) or "weight" in str(c) for c in where):
            x = col("stem")
            lo, hi, sc = ix.stem_band()
            z = np.maximum(lo - x[idx], x[idx] - hi) / sc
            score = np.sqrt(score ** 2 + np.where(np.isfinite(z), np.clip(z, 0, 4) ** 2, 0))
        # ties (common with one-sided targets or filters only) go to the more
        # conventional face, then by name; in a script search, to the surer script first
        tie = typ[idx] if typ is not None else np.zeros(len(idx))
        sure = -np.round(col(f"script_{script}")[idx], 2) if script else np.zeros(len(idx))
        names = ix.name_rank[idx]  # names ranked once per library: same order as sorting the strings
        order = idx[np.lexsort((names, tie, sure, np.round(score, 3)))]
        scores = dict(zip(idx, score))

        # --- one face per family, explain each result
        shown = list(targets) + [m.group(1) for c in where if (m := FILTER_RE.match(c))]
        shown = list(dict.fromkeys(shown))
        shown = [f for f in shown if f in FEATURES or f in EXTRA_FEATURES or f in BLOCKS
                 or f.startswith(("mood_", "construction_"))]
        pct = {feat: ix.sorted_basis(feat, ref_idx is not None) for feat in shown}
        results, seen = [], set()
        # one face per drawing too: Noto Sans Hebrew and Noto Music share Noto Sans's Latin
        drawing = lambda f: f.get("tags", {}).get("drawing")
        live = np.zeros(len(fonts), dtype=bool)
        live[idx[np.isfinite(score)]] = True
        drawn_of = lambda d: [j for j in ix.drawn[d] if live[j]]  # faces of one drawing that scored, in index order
        drawings_seen = {drawing(r) for r in refs + ([glyph_ref] if glyph_ref else [])} - {None}
        first_words = collections.Counter()
        for i in order:
            if not np.isfinite(scores[i]):
                break
            f = fonts[i]
            key = f["name"] if same_family else family_root(f)
            if key in seen:
                continue
            if not same_family and drawing(f) is not None:
                if drawing(f) in drawings_seen:
                    continue
                drawings_seen.add(drawing(f))
                # show the group's main family (shortest name), in the weight that ranked
                i = min(drawn_of(drawing(f)), key=lambda j: (abs((fonts[j]["weight_class"] or 400) - (f["weight_class"] or 400)),
                                                          len(fonts[j]["family"]), fonts[j]["name"]))
                f = fonts[i]
                key = family_root(f)
            word = re.split(r"[\s_-]+", f["family"].strip().lower())[0]
            if not same_family and word not in FOUNDRY_WORDS:
                if first_words[word] >= SUPERFAMILY_MAX:
                    continue
                first_words[word] += 1
            seen.add(key)
            explain = {}
            for feat in shown:
                v = col(feat)[i]
                if np.isfinite(v):
                    explain[feat] = {"value": round(float(v), 3),
                                     "percentile": int(100 * np.searchsorted(pct[feat], v) / len(pct[feat]))}
            results.append({"name": f["name"], "family": f["family"],
                            "score": round(float(scores[i]), 3), "features": explain,
                            "typicality": round(float(typ[i]), 2) if typ is not None else None,
                            **({"glyph_similarity": round(float(gsim[i]), 3)} if gsim is not None else {}),
                            "path": f["path"]})
            if len(results) == k:
                break

        return {
            "query": {"where": list(where), "classes": list(classes), "construction": list(construction), "script": script, "has": list(has), "covers": list(covers),
                      "variable": variable, "axes": list(axes), "targets": targets,
                      "like": ref["name"] if ref else None, "style": style,
                      "like_glyph": [glyph_ref["name"], like_glyph[1]] if glyph_ref else None},
            "passed_filters": int(keep.sum()),
            "families_passed": len(set(ix.root[idx])),
            "results": results,
            "notes": notes,
            "levels": "reference set" if ref_idx is not None else "library",
            "method": "filters are exact; level words, percentiles and scaling come from "
                      + ("the reference set of text faces" if ref_idx is not None else "the whole library")
                      + "; one face per family; pixel fonts "
                      + ("included" if include_pixel else "excluded")
                      + "; trial/demo fonts " + ("included" if include_trials else "excluded")
                      + "; ties go to the more conventional face (lower typicality)",
        }

    if variants is not None:
        return [rank(dict(v)) for v in variants]
    return rank(targets)


def parse_target(t):
    key, _, level = t.partition("=")
    if level.startswith("=") or level in RELATIVE:
        level = level if level in RELATIVE else level[1:]
    try:
        level = float(level)
    except ValueError:
        pass
    return key, level


def cmd_find(args):
    split = lambda v: [x for item in v for x in item.split(",") if x]
    out = find_fonts(
        connect(),
        where=args.where, classes=split(args.is_), has=split(args.has),
        covers=split(args.covers), variable=args.variable, axes=split(args.axis),
        targets=dict(parse_target(t) for t in args.target), like=args.like or None,
        monospace=args.monospace, free=args.free, hinted=args.hinted, text=args.text,
        features=args.features.split(",") if args.features else None,
        style=args.style, k=args.k, same_family=args.same_family,
        levels=args.levels, include_pixel=args.include_pixel, include_trials=args.include_trials,
        like_glyph=tuple(args.like_glyph.rsplit(":", 1)) if args.like_glyph else None)
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return
    q = out["query"]
    print(f"levels from the {out['levels']}; "
          f"{out['passed_filters']} faces in {out['families_passed']} families pass the filters"
          + (f"; closest to {q['like']}" if q["like"] else ""))
    for n in out["notes"]:
        print(f"note: {n}")
    for r in out["results"]:
        expl = "  ".join(f"{k} {v['value']:g} (p{v['percentile']})" for k, v in r["features"].items())
        print(f"  {r['score']:6.3f}  {r['name']:40s} {expl}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("index"); s.add_argument("dirs", nargs="*"); s.set_defaults(fn=cmd_index)
    s = sub.add_parser("recaps", help="recompute coverage/capabilities without re-measuring")
    s.set_defaults(fn=cmd_recaps)
    s = sub.add_parser("list"); s.add_argument("query", nargs="?"); s.set_defaults(fn=cmd_list)
    s = sub.add_parser("describe"); s.add_argument("font"); s.set_defaults(fn=cmd_describe)

    for name, fn in [("glyph", cmd_glyph), ("proportions", cmd_proportions)]:
        s = sub.add_parser(name)
        s.add_argument("font")
        if name == "glyph":
            s.add_argument("glyph", choices=list(GLYPHS))
        else:
            s.add_argument("--features", help=f"comma list from {','.join(FEATURES)}")
        s.add_argument("-k", type=int, default=10)
        s.add_argument("--same-family", action="store_true", help="include the reference's own family")
        s.add_argument("--any-style", action="store_true", help="allow italics for an upright reference and vice versa")
        s.set_defaults(fn=fn)

    s = sub.add_parser("find", help="search by filters and targets, optionally like a reference")
    s.add_argument("--where", action="append", default=[], help="filter, e.g. 'xh_ratio>p75'")
    s.add_argument("--is", dest="is_", action="append", default=[], help=f"class: {', '.join(CLASSES)}")
    s.add_argument("--has", action="append", default=[], help="OpenType feature tags, e.g. tnum,ss01")
    s.add_argument("--covers", action="append", default=[], help="coverage sets, e.g. cyrillic,greek")
    s.add_argument("--variable", action="store_true")
    s.add_argument("--axis", action="append", default=[], help="required variable axes, e.g. opsz")
    s.add_argument("--target", action="append", default=[],
                   help="feature=level: very_low..very_high, a number, or with --like +, ++, -, --")
    s.add_argument("--like", action="append", default=[],
                   help="reference font; repeat for several (their median is used)")
    s.add_argument("--like-glyph", metavar="FONT:GLYPH",
                   help=f"rank by one glyph's shape, e.g. Baskerville:g (glyphs: {GLYPHS})")
    for flag in ("monospace", "free", "hinted", "text"):
        s.add_argument(f"--{flag}", action=argparse.BooleanOptionalAction, default=None)
    s.add_argument("--features", help="features to match the reference on (default all)")
    s.add_argument("--style", choices=["upright", "italic"])
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--same-family", action="store_true")
    s.add_argument("--levels", choices=["reference", "library"], default="reference",
                   help="what level words and percentiles are relative to")
    s.add_argument("--include-pixel", action="store_true", help="keep pixel fonts")
    s.add_argument("--include-trials", action="store_true", help="keep trial/demo/unlicensed fonts")
    s.add_argument("--json", action="store_true", help="print the structured result")
    s.set_defaults(fn=cmd_find)

    args = p.parse_args()
    try:
        args.fn(args)
    except LookupError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
