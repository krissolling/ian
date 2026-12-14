"""Tools for searching a local font library.

Plain functions with flat, typed arguments and JSON-able results, over a
library loaded once per process. mcp_server.py exposes them over MCP; the
MCP tool schemas are derived from the function signatures.

Design rules
- few tools, flat arguments, enums instead of free text where possible;
- plain words for levels ("high", "more") instead of symbols;
- results small and self-explaining, with the next useful step obvious.
"""

import collections
from contextlib import contextmanager
from contextvars import ContextVar
import catalogue_store
import re
from typing import Literal

import numpy as np

import fontsim

# ------------------------------------------------------------- vocabulary

FEATURE_INFO = {
    # proportions and weight
    "xh_ratio": "x-height relative to cap height; high = big lowercase, reads larger at small sizes",
    "asc_ratio": "ascender height relative to cap height; high = tall h, d, l",
    "desc_ratio": "descender depth relative to cap height; high = long p, g, y tails",
    "cap_x_frac": "cap height as a share of the em; high = type looks big at a given point size",
    "width_n": "advance of n relative to x-height, including spacing",
    "advance_no_em": "mean advance of n and o in em, including spacing. Use for wider/narrower at equal point size",
    "stem_em": "mean n, i, l stem thickness in em. Use for stroke thickness at equal point size",
    "width_o": "width of o with its spacing (advance) relative to x-height; high = round, open lowercase",
    "ink_n": "drawn width of n, without spacing, relative to x-height: the letter's own width",
    "ink_o": "drawn width of o, without spacing, relative to x-height",
    "width_H": "width of H relative to cap height; high = wide capitals",
    "width_O": "width of O relative to cap height; high = round capitals (geometric), low = narrow",
    "stem": "lowercase stem thickness relative to x-height: the weight",
    "stem_H": "capital stem thickness relative to cap height",
    "round_stem": "thickness of the o's sides relative to the n's stem",
    # stroke
    "contrast": "thick/thin stroke difference around the o; high = Didone/Bodoni-like, low = monoline",
    "contrast_H": "H stem vs crossbar thickness; high = thin horizontals",
    "stress_x": "stress direction, part 1: positive = vertical stress (rationalist), negative = horizontal",
    "stress_y": "stress direction, part 2: positive or negative = tilted stress (humanist, pen-like)",
    "stress_fit": "how closely thickness follows a broad-nib pen pattern (1 = perfectly)",
    "overshoot": "how far round letters overshoot the x-height and baseline",
    "aperture": "how open c and e are; high = open (humanist, legible), low = closed (grotesque)",
    # spacing
    "space_n": "sidebearings of n relative to x-height",
    "space_o": "sidebearings of o relative to x-height",
    "white": "effective white space beside letters; high = loose, airy spacing",
    "white_n": "effective white space beside n",
    "white_o": "effective white space beside o",
    "counter_n": "inner width of the n relative to x-height; high = open counters",
    "rhythm": "space between letters vs inside them; ~1 = even text rhythm, <1 tight, >1 loose",
    # structure
    "storey_a": "1 = one-storey a (like handwriting), 2 = two-storey a",
    "storey_g": "1 = one-storey g, 2 = two-storey (binocular) g",
    "serif_foot": "serif width at the foot of the H; ~0 = sans serif",
    "serif_height": "how tall serifs are",
    "serif_tip": "thickness of serif tips; ~0.2 = hairline serifs, ~1 = slab serifs",
    "serif_bracket": "how smoothly serifs join the stem; 0 = square (slab, Didone), 1 = bracketed (oldstyle)",
    "terminal": "angle of the cut ending the c/C stroke, degrees: 0 = horizontal, 90 = vertical",
    "bar_H": "height of the H crossbar",
    "bar_A": "height of the A crossbar",
    "bar_e": "height of the e crossbar; high = small eye",
    # extra (searchable, not in the default similarity)
    "conf_Il": "how alike I and l look at small sizes (1 = identical)",
    "conf_l1": "how alike l and 1 look",
    "conf_I1": "how alike I and 1 look",
    "conf_O0": "how alike O and 0 look",
    "conf_rn_m": "how alike rn and m look",
    "conf_cl_d": "how alike cl and d look",
    "confusion": "the worst of the confusable pairs; low = every pair distinct",
    "l_tail": "how far the l's foot curls right; high = tailed l",
    "I_serif": "how wide the I's foot is vs its stem; high = I has serifs or bars",
    "pixel": "share of the o drawn with straight horizontal/vertical lines; ~1 = pixel font",
    "stress": "stress angle in degrees",
}

CLASS_INFO = {
    "sans": "no serifs",
    "serif": "has serifs",
    "slab": "thick, square-ended serifs",
    "hairline_serif": "very thin unbracketed serifs (Didone)",
    "bracketed_serif": "serifs that curve into the stem (oldstyle, transitional)",
    "one_storey_a": "single-bowl a", "two_storey_a": "a with a hook over the bowl",
    "one_storey_g": "single-bowl g", "two_storey_g": "binocular g with an ear",
    "horizontal_terminals": "c/C strokes end with a horizontal cut (Helvetica-like)",
    "angled_terminals": "c/C strokes end with an angled cut",
    "vertical_terminals": "c/C strokes end with a vertical cut",
    "tailed_l": "l with a tail", "serifed_I": "I with serifs or bars",
    "distinct_Il": "I and l easy to tell apart", "distinct_O0": "O and 0 easy to tell apart",
    "clear_confusables": "every confusable pair (Il1, O0, rn/m, cl/d) distinct",
    "marked_zero": "zero with a slash or dot, so it can't be read as O",
    "pointed_apex_A": "capital A comes to a point (Futura, most serifs)",
    "flat_apex_A": "capital A's top is cut flat (Helvetica, Inter)",
    "descending_J": "capital J drops below the baseline",
    "oldstyle_figures": "default figures are oldstyle (x-height, with ascenders/descenders)",
    "lining_figures": "default figures are cap height",
    "distinct_comma": "comma clearly different from period at small sizes",
    "google_fonts": "present in local Google Fonts metadata",
}

COVERAGE_INFO = {
    "basic_latin": "English", "latin1": "Western European", "latin_ext_a": "most European languages",
    "latin_ext_b": "more Latin (Romanian, African, phonetic)", "latin_ext_additional": "Vietnamese, Welsh…",
    "vietnamese": "Vietnamese", "greek": "modern Greek", "cyrillic": "Russian",
    "cyrillic_ext": "Ukrainian, Serbian, Bulgarian…", "hebrew": "Hebrew", "arabic": "Arabic",
    "devanagari": "Hindi, Marathi…", "thai": "Thai", "kana": "Japanese kana", "cjk": "Chinese characters",
    "hangul": "Korean", "math_operators": "maths symbols", "currency": "currency signs",
    "arrows": "arrows", "box_drawing": "box drawing", "punctuation": "extended punctuation",
    "greek_block": "whole Greek block incl. archaic", "cyrillic_block": "whole Cyrillic block",
    "greek_polytonic": "classical/polytonic Greek (Greek Extended)", "ipa": "phonetic alphabet (IPA)",
    "hawaiian": "Hawaiian (macrons and ʻokina)", "technical": "technical symbols (⌘ ⌫ ⏎ …)",
    "emoji": "emoji faces",
}

# Optional construction and mood labels are available after local classification.
CONSTRUCTION_INFO = {
    "sans/glyphic": "inscriptional sans with flared or chiselled strokes",
    "slab/clarendon": "heavy bracketed slab serifs with moderate contrast",
    "sans/humanist": "calligraphic roots, open apertures, varied widths (Gill Sans, Frutiger, Fira)",
    "sans/geometric": "built from circles and straight lines (Futura, Avenir, Montserrat)",
    "sans/grotesque": "19th/early 20th-century sans, quirky, closed (Akzidenz, Franklin Gothic)",
    "sans/neo_grotesque": "rationalised grotesque, even, closed (Helvetica, Univers, Inter)",
    "sans/rounded": "rounded stroke ends and corners",
    "sans/superellipse": "squarish rounds (Eurostile, Microgramma)",
    "serif/humanist_venetian": "early roman, slanted e bar, low contrast (Jenson, Centaur)",
    "serif/old_style_garalde": "Renaissance roman, diagonal stress (Garamond, Bembo, Sabon)",
    "serif/transitional": "18th-century, more vertical stress and contrast (Baskerville, Times)",
    "serif/modern": "high contrast, vertical stress, 19th-century and later",
    "serif/didone": "extreme contrast, hairline unbracketed serifs (Bodoni, Didot)",
    "slab/humanist": "slab serif with humanist construction",
    "slab/geometric": "slab serif on geometric construction (Rockwell, Memphis)",
}
# Also from classify.py. Cross-validated average precision: any 0.94, handwritten 0.89, formal 0.84.
SCRIPT_INFO = {
    "any": "any script or handwriting: joined or pen-drawn letters",
    "handwritten": "looks written by hand, from casual to careful",
    "formal": "copperplate and other formal, flowing scripts, as on wedding invitations",
}
MOOD_INFO = {m: f"how {m} the font feels, 0-100 (Google Fonts' rating, or predicted)" for m in [
    "artistic", "awkward", "business", "calm", "childlike", "competent", "cute", "fancy",
    "futuristic", "loud", "playful", "rugged", "sincere", "stiff", "vintage"]}

LEVEL_WORDS = ["min", "very_low", "low", "mid", "high", "very_high", "max"]
RELATIVE_WORDS = {"much_less": "--", "less": "-", "same": "=", "more": "+", "much_more": "++"}

Feature = Literal[tuple(FEATURE_INFO)]
ClassName = Literal[tuple(CLASS_INFO)]
Coverage = Literal[tuple(COVERAGE_INFO)]
Level = Literal[tuple(LEVEL_WORDS + list(RELATIVE_WORDS))]
GlyphChar = Literal[tuple(fontsim.GLYPHS)]
Construction = Literal[tuple(CONSTRUCTION_INFO)]
Mood = Literal[tuple(MOOD_INFO)]
ScriptKind = Literal[tuple(SCRIPT_INFO)]


def level_word(pct):
    """Percentile (0-100, against the reference text faces) -> a plain word."""
    for word, cut in (("very_low", 5), ("low", 25), ("mid", 75), ("high", 95)):
        if pct < cut:
            return word
    return "very_high"


# ---------------------------------------------------------------- library

class Library:
    """The indexed library, loaded once: faces, feature columns, reference set."""

    def __init__(self):
        self.db = fontsim.connect()
        self.generation = fontsim.database_generation(fontsim.DB_PATH)
        self.fonts = fontsim.load_library(self.db)
        self.cols = {}
        self.by_name = {f["name"]: f for f in self.fonts}
        self._members = None
        self._lower = None
        by_name = {f["name"]: i for i, f in enumerate(self.fonts)}
        self.ref_idx = np.array([by_name[n] for n in fontsim.reference_names() if n in by_name], int)
        self.by_id = {f["id"]: f for f in self.fonts}
        self.pos = {f["id"]: i for i, f in enumerate(self.fonts)}

    def col(self, key):
        if key not in self.cols:
            self.cols[key] = fontsim.column(self.fonts, key)
        return self.cols[key]

    def basis(self, key):
        x = self.col(key)
        b = x[self.ref_idx] if len(self.ref_idx) >= 8 else x
        b = b[np.isfinite(b)]
        return b if len(b) >= 8 else x[np.isfinite(x)]

    def percentile(self, key, v):
        b = fontsim.library_index(self.fonts, self.cols).sorted_basis(key, True)
        return int(100 * np.searchsorted(b, v) / len(b)) if len(b) else None

    def percentile_all(self, key, v):
        """Percentile against the whole library (for tags, not measured features)."""
        x = fontsim.library_index(self.fonts, self.cols).sorted_basis(key, False)
        return int(100 * np.searchsorted(x, v) / len(x)) if len(x) else None

    def scale(self, key):
        return fontsim.library_index(self.fonts, self.cols).scale(key, True)

    def resolve(self, name, notes=None):
        """The face for a name; if it wasn't an exact face or family name, say
        which face was used in `notes` (a list) so the caller can check."""
        f = fontsim.resolve(self.fonts, name)
        n = fontsim.resolve_note(name, f)
        if n and notes is not None:
            notes.append(n)
        return f

    def index(self, f):
        return self.pos[f["id"]]

    def family(self, f):
        if self._members is None:
            members = collections.defaultdict(list)
            for g in self.fonts:
                members[fontsim.family_root(g)].append(g)
            self._members = members
        return self._members[fontsim.family_root(f)]


_LIB = None


def refresh_if_changed():
    """Refresh only at the boundary of an MCP request, never during a nested search."""
    global _LIB
    if _LIB is not None and _LIB.generation != fontsim.database_generation(fontsim.DB_PATH):
        fontsim._NAME_INDEX.pop(id(_LIB.fonts), None)
        if getattr(_LIB, "catalogue", None):
            _LIB.catalogue.db.close()
        _LIB.db.close()
        _LIB = None


def library():
    global _LIB
    if _LIB is None:
        if not fontsim.DB_PATH.is_file():
            raise LookupError("Index your font folders with uv run --locked ian.py index FOLDER first.")
        _LIB = Library()
    return _LIB


# ------------------------------------------------------------------ tools

# Scope the immutable mask to this request, including recursive exclusion and pairing.
_eligible = ContextVar("eligible", default=None)


@contextmanager
def matching_text(lines):
    store = catalogue_store.get(library())
    mask = store.mask(lines) if store else None
    token = _eligible.set(mask)
    try:
        yield mask
    finally:
        _eligible.reset(token)


def _drop_unknown_like(like, other_settings):
    """A note if no `like` font is in the library but the search can go ahead on its other settings; None otherwise.
    With nothing else to search on, raises a message that can be shown to the designer."""
    if not like:
        return None
    lib = library()
    try:
        fontsim.resolve_refs(lib.fonts, like, [])
        return None
    except LookupError:
        pass
    names = " or ".join(like)
    if any(other_settings):
        return f"{names} is not in the library, so this search uses your other requirements only."
    close = [m["name"] for q in like for m in find_font_names(q, k=3)["matches"]][:3]
    hint = f" Similar names: {', '.join(close)}." if close else ""
    raise LookupError(f"{names} is not in the library.{hint} What do you like about it?")


def find_font_names(query: str, k: int = 10) -> dict:
    """Look up font names in the library: exact, prefix, substring and fuzzy matches.

    Use this when a user names a font and you're unsure of the exact name or
    whether it's in the library. Returns faces, each with its family.
    """
    lib = library()
    q = query.strip().lower()
    if not q or k < 1:
        raise LookupError("Provide a font name and a positive result count")
    names, fams = fontsim._name_index(lib.fonts)
    if lib._lower is None:
        lib._lower = [(f["name"].lower(), f) for f in lib.fonts]
    hits = [f for name, f in lib._lower if q in name]
    if q in fams:
        hits.extend(f for f in fams[q] if q not in f["name"].lower())
    hits.sort(key=lambda f: (f["name"].lower() != q, f["family"].lower() != q, not f["name"].lower().startswith(q), len(f["name"])))
    if len(hits) < k:
        for n in fontsim.close_names(lib.fonts, q, k):
            if names[n] not in hits:
                hits.append(names[n])
    store = catalogue_store.get(lib)
    extra = {}
    if store and q not in names and q not in fams:
        source = store.db.execute("select name,uid from faces where family=? collate nocase or name=? collate nocase or ps=? collate nocase limit 1", (q,q,q)).fetchone()
        if source:
            extra = dict(catalogue_match=source["name"], source_id=source["uid"],
                         note="Found in the source catalogue. Use catalogue_fonts to inspect versions.")
    if q in fams and all(f["italic"] for f in fams[q]):
        extra["note"] = "This family only has italic or oblique cuts in the visual index."
    matches = [{"name": f["name"], "family": f["family"], "style": f["style"]} for f in hits[:k]]
    if "source_id" in extra:
        face = store.db.execute("select name,family,style from faces where uid=?", (extra["source_id"],)).fetchone()
        matches = [dict(face, source_id=extra["source_id"]), *matches[:k-1]]
    return {**extra, "query": query, "matches": matches,
            "in_library": q in names or q in fams or "source_id" in extra,
            "match": "exact_face" if q in names else "exact_family" if q in fams else "catalogue" if "source_id" in extra else "suggested" if hits else "missing"}


def describe_font(name: str) -> dict:
    """Everything known about one face: measured features in plain words, coverage,
    OpenType features, variable axes, licence and its family.

    Feature levels compare against conventional text faces (the reference set).
    """
    lib = library()
    notes = []
    f = lib.resolve(name, notes)
    feats = {}
    for k in FEATURE_INFO:
        v = f["features"].get(k, float("nan"))
        if not np.isfinite(v):
            continue
        p = lib.percentile(k, v)
        feats[k] = {"value": round(float(v), 3), "percentile": p,
                    **({"level": level_word(p)} if k not in ("storey_a", "storey_g") else {})}
    caps = f["caps"]
    store = catalogue_store.get(lib)
    classes = [c for c, conds in fontsim.CLASSES.items() if _passes(f, conds)]
    return {
        "name": f["name"], "family": f["family"], "style": f["style"], "italic": f["italic"],
        "weight_class": f["weight_class"], "path": f["path"],
        "source_id": store.ids.get(f["id"]) if store else None,
        "classes": classes,
        "features": feats,
        "missing": f["features"].get("_missing", {}),
        "construction": _construction(f),
        "mood": _mood(lib, f),
        "covers": [k for k, v in caps.get("blocks", {}).items() if v >= 0.95],
        "opentype_features": sorted(set(caps.get("gsub", [])) | set(caps.get("gpos", []))),
        "axes": caps.get("axes", []),
        "monospace": caps.get("monospace"), "license": caps.get("license"), "free": caps.get("free"),
        "google_fonts_rank": None if not np.isfinite(f["gf_rank"]) else int(f["gf_rank"]),
        "family_faces": len(lib.family(f)),
        "family_weights": int(lib.col("family_weights")[lib.index(f)]),
        "preinstalled_macos": bool(caps.get("macos")),
        **({"notes": notes} if notes else {}),
    }


def _construction(f):
    """Top construction classes with probability, and whether Google tagged them."""
    t = f.get("tags") or {}
    top = sorted(t.get("construction", {}).items(), key=lambda kv: -kv[1])[:2]
    return {"classes": [{"class": c, "probability": p} for c, p in top if c in CONSTRUCTION_INFO],
            "source": "Google Fonts tag" if t.get("source") == "google" else "predicted"}


def _mood(lib, f):
    """Moods this face scores high on (library top quarter), strongest first."""
    out = {}
    for m, v in (f.get("tags") or {}).get("mood", {}).items():
        if m in MOOD_INFO and np.isfinite(v):
            p = lib.percentile_all(f"mood_{m}", v)
            if p >= 75:
                out[m] = {"value": v, "percentile": p}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["percentile"]))


def _passes(f, conds):
    for cond in conds:
        key, op, val = fontsim.FILTER_RE.match(cond).groups()
        x = f["gf_rank"] if key == "gf_rank" else f["features"].get(key, np.nan)
        if not np.isfinite(x):
            return False
        val = float(val)
        if not {"<": x < val, "<=": x <= val, ">": x > val, ">=": x >= val,
                "==": np.isclose(x, val), "=": np.isclose(x, val)}[op]:
            return False
    return True


def compare_fonts(a: str, b: str, k: int = 8) -> dict:
    """How face b differs from face a: the biggest measured differences first,
    in plain words, plus differences in coverage, axes and licence.

    Differences use conventional text-face spreads, not visibility thresholds.
    overall_distance is RMS over all shared default features, capped at four spreads each.
    """
    lib = library()
    notes = []
    fa, fb = lib.resolve(a, notes), lib.resolve(b, notes)
    diffs, squares = [], []
    for key in fontsim.FEATURES:
        va, vb = fa["features"].get(key, np.nan), fb["features"].get(key, np.nan)
        if not (np.isfinite(va) and np.isfinite(vb)):
            continue
        d = (vb - va) / lib.scale(key)
        squares.append(min(abs(d), 4.0) ** 2)
        if abs(d) >= 0.5:
            diffs.append({"feature": key, "a": round(float(va), 3), "b": round(float(vb), 3),
                          "difference": round(float(d), 2),
                          "says": f"{fb['name']} has {'more' if d > 0 else 'less'} {key}"
                                  f" ({FEATURE_INFO[key]})"})
    diffs.sort(key=lambda x: -abs(x["difference"]))
    ca, cb = fa["caps"], fb["caps"]
    cov_a = {k for k, v in ca.get("blocks", {}).items() if v >= 0.95}
    cov_b = {k for k, v in cb.get("blocks", {}).items() if v >= 0.95}
    return {
        "a": fa["name"], "b": fb["name"],
        "overall_distance": round(float(np.sqrt(np.mean(squares))), 2) if squares else None,
        "shared_features": len(squares),
        "biggest_differences": diffs[:k],
        "only_a_covers": sorted(cov_a - cov_b), "only_b_covers": sorted(cov_b - cov_a),
        "axes": {"a": [x["tag"] for x in ca.get("axes", [])], "b": [x["tag"] for x in cb.get("axes", [])]},
        "free": {"a": ca.get("free"), "b": cb.get("free")},
        **({"notes": notes} if notes else {}),
    }


def font_family(name: str) -> dict:
    """All faces in a font's family: weights, styles, italics and variable axes."""
    lib = library()
    notes = []
    f = lib.resolve(name, notes)
    members = sorted(lib.family(f), key=lambda g: (g["italic"], g["weight_class"] or 0, g["name"]))
    axes = sorted({a["tag"] for g in members for a in g["caps"].get("axes", [])})
    return {
        "family": f["family"],
        "faces": [{"name": g["name"], "style": g["style"], "weight_class": g["weight_class"],
                   "italic": g["italic"], "variable": bool(g["caps"].get("axes"))} for g in members],
        "weight_classes": sorted({g["weight_class"] for g in members if g["weight_class"]}),
        "has_italics": any(g["italic"] for g in members),
        "variable_axes": axes,
        "weight_count": int(lib.col("family_weights")[lib.index(f)]),
        **({"notes": notes} if notes else {}),
    }


PAIR_FEATURES = ("xh_ratio", "cap_x_frac", "width_n")  # what a pair should share: x-height and proportions
PAIR_POOL = 1500
PAIR_FIRSTS = 60  # only the search's best results are matched, so its other arguments still count
PAIR_NEAR = 200  # partners come from the pool's most conventional faces, unless they share a superfamily
PAIR_WEIGHTS = (300, 500)  # pair text-range cuts, not a hairline with a black
PAIR_WORDS = {"sans", "serif", "slab", "text", "display", "mono", "pro", "std", "next", "new", "neue", "variable", "vf"}


def _pair_kind(f):
    """"serif" or "sans", or None for anything else (slab counts as serif)."""
    for kind in ("serif", "sans"):
        if _passes(f, fontsim.CLASSES[kind]):
            return kind
    return None


def _pair_key(f):
    """A superfamily's name: Source Serif 4 and Source Sans 3 both give "source"."""
    words = re.split(r"[\s_-]+", f["family"].lower())
    return " ".join(w for w in words if w not in PAIR_WORDS and not w.isdigit())


def _pair_gap(lib, a, b):
    """Mean difference over PAIR_FEATURES, in spreads of text faces; inf if not measured."""
    gaps = [abs(a["features"].get(key, np.nan) - b["features"].get(key, np.nan)) / lib.scale(key) for key in PAIR_FEATURES]
    return float(np.mean(gaps)) if np.all(np.isfinite(gaps)) else float("inf")


def _pair_pool(lib, args, kind):
    """Upright text-range faces of one kind that meet the arguments shared by both fonts of a pair, best first."""
    shared = {key: args[key] for key in ("free", "covers", "preinstalled_macos", "has_italics", "min_weights", "include_pixel", "include_trials") if args.get(key) is not None}
    res = search_fonts(classes=[kind], monospace=False, style="upright", text_face=args.get("text_face") is not False, k=PAIR_POOL, **shared)["results"]
    faces = [lib.by_name[r["name"]] for r in res]
    return _PartnerPool([f for f in faces if PAIR_WEIGHTS[0] <= (f["weight_class"] or 400) <= PAIR_WEIGHTS[1]])


def _pair_values(faces):
    return np.array([[f["features"].get(k, np.nan) for k in PAIR_FEATURES]
                     for f in faces], float).reshape(-1, len(PAIR_FEATURES))


class _PartnerPool:
    def __init__(self, faces):
        self.groups = collections.defaultdict(list)
        for f in faces:
            self.groups[_pair_key(f)].append(f)
        self.leading = faces[:PAIR_NEAR]
        self.matrix = _pair_values(self.leading)


def _best_partner(lib, f, pool):
    """Score a stable, ordered pool. Prefer an available superfamily counterpart."""
    own = [g for g in pool.groups[_pair_key(f)] if g["family"] != f["family"]]
    near = own or pool.leading
    if not near:
        return None
    matrix = _pair_values(own) if own else pool.matrix
    gaps = np.mean(np.abs(matrix - _pair_values([f])) / [lib.scale(k) for k in PAIR_FEATURES], axis=1)
    gaps[~np.isfinite(gaps)] = np.inf
    for i, g in enumerate(near):
        if f["family"] == g["family"]:
            gaps[i] = np.inf
    i = int(gaps.argmin())
    return ((not own, float(gaps[i])), near[i]) if np.isfinite(gaps[i]) else None


def _pair_search(pair_with, args, k):
    lib = library()
    other = {"serif": "sans", "sans": "serif"}
    args = {**args, "monospace": False if args.get("monospace") is None else args["monospace"]}
    classes = [c for c in args.get("classes") or [] if c not in other]
    if pair_with != "any":
        notes = []
        anchor = lib.resolve(pair_with, notes)
        kind = _pair_kind(anchor)
        asked = [c for c in args.get("classes") or [] if c in other]
        wanted = classes + (asked or ([other[kind]] if kind else []))
        res = search_fonts(**{**args, "classes": wanted}, k=PAIR_POOL)
        faces = [(r, lib.by_name[r["name"]]) for r in res["results"]]
        faces = [(r, f) for r, f in faces if f["family"] != anchor["family"]]
        own = [(r, f) for r, f in faces if _pair_key(f) == _pair_key(anchor)]
        # own superfamily first, then the search's best results by how closely they match
        rest = [x for x in faces[:PAIR_FIRSTS] if x not in own]
        order = sorted(own, key=lambda x: _pair_gap(lib, anchor, x[1])) + sorted(rest, key=lambda x: _pair_gap(lib, anchor, x[1]))
        results = [{**r, "pairs_with": anchor["name"], "same_superfamily": _pair_key(f) == _pair_key(anchor),
                    "proportion_gap": round(_pair_gap(lib, anchor, f), 2)}
                   for r, f in order[:k] if np.isfinite(_pair_gap(lib, anchor, f))]
        return {**res, "results": results, "notes": res["notes"] + notes}
    firsts = search_fonts(**args, k=PAIR_POOL)  # requested classes apply to each leading face
    pools = {kind: _pair_pool(lib, args, kind) for kind in other}
    pairs, leaders = [], 0
    for r in firsts["results"]:
        f = lib.by_name[r["name"]]
        kind = _pair_kind(f)
        if kind is None or not PAIR_WEIGHTS[0] <= (f["weight_class"] or 400) <= PAIR_WEIGHTS[1]:
            continue
        leaders += 1
        if leaders > PAIR_FIRSTS:
            break
        best = _best_partner(lib, f, pools[other[kind]])
        if best:
            pairs.append((*best, r, f))
    pairs.sort(key=lambda x: x[0])
    results, used = [], set()
    for (different, gap), g, r, f in pairs:
        if f["family"] in used or g["family"] in used:
            continue
        used |= {f["family"], g["family"]}
        results.append({**r, "partner": {"name": g["name"], "family": g["family"], "path": g["path"]},
                        "same_superfamily": not different, "proportion_gap": round(gap, 2)})
        if len(results) == k:
            break
    return {**firsts, "results": results}


def _exclude_fonts(exclude, args, k):
    """Search without the excluded families. A family name only counts if it starts with the name given."""
    exclude = [exclude] if isinstance(exclude, str) else exclude
    names = [n.strip().lower() for n in exclude if n.strip()]
    known = {f["family"].lower() for f in library().fonts}
    gone = lambda r: any(t == n or t.startswith(n + " ") for n in names for t in (r["family"].lower(), r["name"].lower()))  # noqa: E731
    out = search_fonts(**args, k=k + 6 * len(names))
    kept = [r for r in out["results"] if not gone(r)]
    out["excluded"] = sorted({r["family"] for r in out["results"] if gone(r)})
    out["results"] = kept[:k]
    unknown = [n for n in names if not any(f == n or f.startswith(n + " ") for f in known)]
    if unknown:
        out["notes"].insert(0, f"Nothing in the library is called {', '.join(unknown)}, so nothing was excluded for that name.")
    return out


def search_fonts(
    like: list[str] | None = None,
    targets: dict[Feature, Level | float] | None = None,
    classes: list[ClassName] | None = None,
    construction: list[Construction] | None = None,
    category: Literal["neogrotesque"] | None = None,
    script: ScriptKind | None = None,
    mood: dict[Mood, Level] | None = None,
    glyph: GlyphChar | None = None,
    glyph_like: str | None = None,
    covers: list[Coverage] | None = None,
    opentype_features: list[str] | None = None,
    axes: list[str] | None = None,
    variable: bool | None = None,
    monospace: bool | None = None,
    free: bool | None = None,
    text_face: bool | None = None,
    has_italics: bool | None = None,
    min_weights: int | None = None,
    weights_from: int | None = None,
    weights_to: int | None = None,
    preinstalled_macos: bool | None = None,
    style: Literal["upright", "italic"] | None = None,
    filters: list[str] | None = None,
    pair_with: str | None = None,
    include_pixel: bool = False,
    include_trials: bool = False,
    exclude: list[str] | None = None,
    k: int = 10,
) -> dict:
    """Search the library. Every argument is optional; combine freely.

    like          fonts to resemble (several = per-feature median). If the font asked
                  for isn't in the library, list 2-4 well-known close relatives
                  of it instead (e.g. Myriad -> Frutiger, Segoe UI): names not in
                  the library are skipped with a note. Add its construction.
    targets       feature -> level. Absolute: min, very_low, low, mid, high,
                  very_high, max (high/very_high mean "at least", low/very_low
                  "at most"), or a number. Relative to `like`: much_less, less,
                  same, more, much_more.
    classes       structural classes, e.g. ["serif", "two_storey_g"]
    construction  any of these construction classes, e.g. ["sans/humanist"]
                  (Google Fonts' tag, or predicted for other fonts)
    category      "neogrotesque" = the Helvetica, Univers, Akzidenz-Grotesk kind of sans,
                  measured against a list of those faces; whole families qualify
    script        script or handwriting: "any", "handwritten" or "formal"
    mood          mood -> level, e.g. {"calm": "high", "playful": "low"}; levels
                  as for targets, compared with the whole library
    glyph, glyph_like   rank by one letter's shape: glyph "g", glyph_like
                  "Baskerville" = "a g like Baskerville's" (default: the first `like`)
    covers        languages/scripts that must be covered, e.g. ["cyrillic"]
    opentype_features  tags that must be present, e.g. ["tnum", "smcp"]
    axes, variable     required axes, e.g. ["opsz", "wght"]. False = static faces only
    monospace, free, text_face   True/False to require or exclude; monospace faces
                  and weights under 300 are left out unless the search is about them
                  (text_face True = conventional text faces only, False = display)
    has_italics   True = the family has italic or oblique faces
    min_weights   the family offers at least this many weights (variable
                  fonts count every 100 step of their wght range)
    weights_from, weights_to   the family reaches at least this light / this heavy,
                  e.g. ExtraLight through Bold = weights_from 200, weights_to 700
    preinstalled_macos  True for indexed macOS system fonts
    style         "italic" only if italics are asked for; results are upright
                  otherwise (with `like`: matches it; with `script`: either)
    filters       exact conditions, e.g. ["weight_class>=600", "contrast<1"]
    pair_with     a font to pair with: results are the opposite kind (serif for a sans,
                  sans for a serif), its own family's counterpart first, then the closest
                  x-height and proportions. "any" returns serif and sans pairs instead, each
                  result with a "partner"; the other arguments describe the first of each pair
    include_pixel, include_trials   allow pixel designs or trial versions, both excluded by default
    exclude       fonts to leave out, with their relatives: "Helvetica" also drops Helvetica Neue
    k             number of results (one face per family)
    """
    return _search_fonts(**locals())


def _search_fonts(*, like=None, targets=None, classes=None, construction=None, category=None, script=None, mood=None,
                  glyph=None, glyph_like=None, covers=None, opentype_features=None, axes=None, variable=None,
                  monospace=None, free=None, text_face=None, has_italics=None, min_weights=None, weights_from=None,
                  weights_to=None, preinstalled_macos=None, style=None, filters=None, pair_with=None, exclude=None,
                  k=10, variants=None, include_pixel=False, include_trials=False):
    """search_fonts, plus `variants`: a list of target dicts searched in one pass (see fontsim.find_fonts);
    returns a list of outputs, one per dict. Not a model tool."""
    if k < 1:
        raise LookupError("k must be positive")
    if not library().fonts:
        raise LookupError("No measured faces. Use catalogue_fonts for source-only searches or index desktop fonts.")
    if pair_with:
        args = {key: v for key, v in locals().items() if key not in ("pair_with", "k", "variants")}
        return _pair_search(pair_with, args, k)
    if exclude:
        args = {key: v for key, v in locals().items() if key not in ("exclude", "k", "variants")}
        return _exclude_fonts(exclude, args, k)
    lib = library()
    filters = list(filters or [])
    if variable is False:
        if axes:
            raise LookupError("A static face cannot have variable axes")
        filters.append("variable==0")
    if has_italics is not None:
        filters.append(f"family_italics=={int(has_italics)}")
    if min_weights:
        filters.append(f"family_weights>={int(min_weights)}")
    if weights_from:
        filters.append(f"family_lightest<={int(weights_from)}")
    if weights_to:
        filters.append(f"family_heaviest>={int(weights_to)}")
    if preinstalled_macos is not None:
        filters.append(f"macos=={int(preinstalled_macos)}")
    def words(targets):
        tg = {}
        for key, level in list((targets or {}).items()) + [(f"mood_{m}", v) for m, v in (mood or {}).items()]:
            if isinstance(level, str) and level in RELATIVE_WORDS:
                level = RELATIVE_WORDS[level]
            tg[key] = level
        return tg
    tg = words(targets)
    like = [like] if isinstance(like, str) else like
    missing_note = _drop_unknown_like(like, [targets, classes, construction, script, mood, covers, opentype_features, axes,
                                             filters, variable, monospace, has_italics, min_weights])
    if missing_note:
        like = None
    if style is None and not (like or glyph_like or script):
        style = "upright"
    # what a designer assumes: no typewriter faces or hairline cuts unless the search is about them
    asked = like or glyph_like or script or include_pixel
    if monospace is None and not asked:
        monospace = False
    if not asked and "stem" not in (targets or {}) and not any("stem" in c or "weight" in c for c in filters) \
            and not weights_from and not min_weights:
        filters.append("weight_class>=300")
    like_glyph = None
    if glyph:
        src = glyph_like or (like[0] if like else None)
        if not src:
            raise LookupError("glyph needs glyph_like (or like): whose glyph should it resemble?")
        like_glyph = (src, glyph)
    out = fontsim.find_fonts(
        lib.db, where=filters or (), classes=classes or (), has=opentype_features or (),
        eligible=_eligible.get(), include_pixel=include_pixel, include_trials=include_trials,
        covers=covers or (), variable=bool(variable), axes=axes or (), monospace=monospace,
        free=free, text=text_face, targets=tg, like=like or None, style=style, k=k,
        like_glyph=like_glyph, fonts=lib.fonts, cols=lib.cols, construction=construction or (), script=script, category=category,
        variants=None if variants is None else [words(v) for v in variants])
    for o in (out if variants is not None else [out]):
        use_ref = text_face is True and o["levels"] == "reference set"
        o["levels"] = "reference set" if use_ref else "library"
        ix = fontsim.library_index(lib.fonts, lib.cols)
        for r in o["results"]:
            for key, v in r["features"].items():
                if not use_ref:
                    b = ix.sorted_basis(key, False)
                    val = ix.col(key)[ix.by_name[r["name"]]]
                    v["percentile"] = int(100 * np.searchsorted(b, val) / len(b)) if len(b) else None
                if (key in FEATURE_INFO or key.startswith("mood_")) and key not in ("storey_a", "storey_g"):
                    v["level"] = level_word(v["percentile"])
        o.pop("method", None)
        if not o["results"]:
            if not include_pixel and any("pixel" in c for c in filters):
                o["notes"].append("Pixel designs are excluded. Set include_pixel=true to allow them.")
            if not o["passed_filters"]:
                o["notes"].append("No face passed all filters. Check coverage, style, weight and excluded variants.")
        if missing_note:
            o["notes"].insert(0, missing_note)
    return out


def vocabulary() -> dict:
    """What the library can search on: features (with meanings), classes,
    level words, coverage sets and the glyphs with shape search.

    Call this first if unsure which feature or class matches a request.
    """
    return {
        "features": FEATURE_INFO,
        "classes": CLASS_INFO,
        "construction": CONSTRUCTION_INFO,
        "script": SCRIPT_INFO,
        "categories": ["neogrotesque"] if fontsim.CATEGORIES.is_file() else [],
        "moods": list(MOOD_INFO),
        "absolute_levels": LEVEL_WORDS,
        "relative_levels": list(RELATIVE_WORDS),
        "coverage": COVERAGE_INFO,
        "shape_search_glyphs": list(fontsim.GLYPHS),
        "notes": [
            "Absolute levels and percentiles use the library unless text_face=true. Relative steps use reference spreads.",
            "Use shortlist for hard changes, shaped coverage and digit checks. Use fit_text for real line lengths.",
            "results are one face per family; use font_family to see the rest",
            "Construction, script and mood require optional local tags. Use classes for direct measurements.",
            "not known: blackletter, brush lettering and decorative novelty styles, moods outside the list, history/period beyond construction, "
            "app availability (Canva, Adobe, Office, Windows), price, foundry; "
            "The google_fonts class requires local Google Fonts metadata.",
            "a name that isn't an exact face or family resolves to the closest name and "
            "adds a note: check it before treating it as the font the user meant",
        ],
    }


HOLD_BANDS = {"tight": 0.25, "normal": 0.5, "loose": 1.0}  # half-width, in library robust spreads
VARY_WORDS = ("much_less", "less", "more", "much_more")


def alternatives(
    anchor: str,
    hold: dict[Feature, Literal["tight", "normal", "loose"]] | list[Feature] | None = None,
    vary: dict[Feature, Literal["much_less", "less", "more", "much_more"]] | None = None,
    keep_kind: bool = True,
    exclude: list[str] | None = None,
    k: int = 10,
) -> dict:
    """Alternatives to one font: keep some characteristics, change others.

    anchor     the font to start from (other families only are returned)
    hold       characteristics that must stay within a band around the anchor's value:
               a list (band "normal") or feature -> "tight" | "normal" | "loose"
    vary       soft preferences (much_less | less | more | much_more). Use shortlist for strict directions
    keep_kind  stay the same kind as the anchor: serif or sans, monospace or not
    exclude    fonts to leave out, with their relatives
    Ranked by overall closeness to the anchor plus the vary targets. Holds are never
    loosened: if nothing meets them all, the result is empty with how many fonts meet each.
    """
    lib = library()
    ref = fontsim.resolve(lib.fonts, anchor)
    notes = [n] if (n := fontsim.resolve_note(anchor, ref)) else []
    hold = dict.fromkeys(hold, "normal") if isinstance(hold, list) else dict(hold or {})
    vary = dict(vary or {})
    if both := set(hold) & set(vary):
        raise LookupError(f"{', '.join(sorted(both))} can't be both held and varied")
    for f, w in vary.items():
        if w not in VARY_WORDS:
            raise LookupError(f"vary {f}: use one of {', '.join(VARY_WORDS)}")
    bands, filters = {}, []
    for f, w in hold.items():
        v = ref["features"].get(f, np.nan) if f not in ("ink_n", "ink_o") else float(fontsim.column([ref], f)[0])
        if not np.isfinite(v):
            return {"anchor": ref["name"], "anchor_values": {}, "bands": {}, "vary": vary,
                    "kind": [], "passed_filters": 0, "results": [], "status": "unverified",
                    "notes": notes + [f"{ref['name']} has no {f}, so it can't be held"]}
        if ("_libscale", f) not in lib.cols:
            lib.cols["_libscale", f] = fontsim.scale_stats(lib.col(f))[1]
        half = HOLD_BANDS[w] * lib.cols["_libscale", f]
        bands[f] = (round(float(v - half), 4), round(float(v + half), 4))
        filters += [f"{f}>={v - half:.6g}", f"{f}<={v + half:.6g}"]
    classes, monospace = [], None
    if keep_kind:
        foot = ref["features"].get("serif_foot", np.nan)
        if np.isfinite(foot):
            classes.append("serif" if foot > 0.2 else "sans")
        monospace = bool(ref["caps"].get("monospace"))
    out = search_fonts(like=[ref["name"]], targets=vary or None, classes=classes or None, filters=filters or None,
                       monospace=monospace, exclude=exclude, k=k)
    pos = lib.cols["_by_name"]  # exact name -> index, kept by find_fonts
    for r in out["results"]:
        f = lib.fonts[pos[r["name"]]]
        r["held"] = {h: round(float(fontsim.column([f], h)[0]), 4) for h in bands}
    if not out["results"] and bands:
        base = search_fonts(like=[ref["name"]], classes=classes or None, monospace=monospace, exclude=exclude, k=1)
        pool = base.get("passed_filters")
        each = {}
        for h, (lo, hi) in bands.items():
            r = search_fonts(like=[ref["name"]], classes=classes or None, monospace=monospace, exclude=exclude,
                             filters=[f"{h}>={lo}", f"{h}<={hi}"], k=1)
            each[h] = r.get("passed_filters")
        notes.append(f"No font meets every hold. Of {pool} candidates, each hold alone keeps: "
                     + ", ".join(f"{h} {n}" for h, n in each.items()) + ". Loosen or drop one to see more.")
    anchor_vals = {h: round(float(fontsim.column([ref], h)[0]), 4) for h in list(bands) + list(vary)}
    return {"anchor": ref["name"], "anchor_values": anchor_vals, "bands": bands, "vary": vary,
            "kind": classes + (["monospace"] if monospace else []), "passed_filters": out.get("passed_filters"),
            "results": out["results"], "notes": notes + out.get("notes", [])}


def alternatives_many(anchor: str, varies: list[dict], keep_kind: bool = True, k: int = 10) -> list[dict]:
    """alternatives(anchor, vary=v, keep_kind, k) for each v in `varies`, in one pass: the filters, the anchor
    and the per-feature distances are computed once. Same results as separate calls. Not a model tool."""
    lib = library()
    ref = fontsim.resolve(lib.fonts, anchor)
    for v in varies:
        for f, w in v.items():
            if w not in VARY_WORDS:
                raise LookupError(f"vary {f}: use one of {', '.join(VARY_WORDS)}")
    classes, monospace = [], None
    if keep_kind:
        foot = ref["features"].get("serif_foot", np.nan)
        if np.isfinite(foot):
            classes.append("serif" if foot > 0.2 else "sans")
        monospace = bool(ref["caps"].get("monospace"))
    outs = _search_fonts(like=[ref["name"]], classes=classes or None, monospace=monospace, k=k, variants=[dict(v) for v in varies])
    return [{"anchor": ref["name"], "vary": dict(v), "passed_filters": o.get("passed_filters"), "results": o["results"],
             "notes": o.get("notes", [])} for v, o in zip(varies, outs)]


TOOLS = [search_fonts, alternatives, describe_font, compare_fonts, font_family, find_font_names, vocabulary]
