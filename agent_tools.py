"""Bounded shortlists with explicit constraints and evidence from the font files."""

import collections
import inspect
import math
import re
from typing import Literal

import uharfbuzz as hb
from pydantic import ConfigDict, Field, ValidationError, create_model, model_validator

import fontsim
import catalogue_store
import tools

_HELP = {
    "targets": "Soft measurements and levels. For condensed designs use advance_no_em low.",
    "classes": "All required structural traits.",
    "construction": "Any of these catalogue or predicted labels.",
    "script": "Handwriting style. Use lines for exact text and covers for broader writing system coverage.",
    "covers": "At least 95% coverage of each named character set.",
    "filters": "Numeric conditions, e.g. weight_class>=600 or contrast<1.5.",
    "variable": "True for variable, false for static. Omit for either.",
    "include_pixel": "Allow pixel designs and remove the implicit proportional-face preference.",
    "include_trials": "Include fonts labelled as trials or demos.",
    "opentype_features": "Declared feature tags. Use require_effect to check actual copy.",
}


@model_validator(mode="before")
@classmethod
def _check_keys(cls, data):
    if isinstance(data, dict) and "width" in data:
        raise ValueError(
            "Use targets={'advance_no_em':'low'} for a narrow preference or lines and max_em for exact fit."
        )
    return data


# Validate nested search options against the same signature MCP advertises.
_Criteria = create_model(
    "Criteria",
    __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
    __validators__={"check_keys": _check_keys},
    **{
        key: (p.annotation, Field(default=p.default, description=_HELP.get(key)))
        for key, p in inspect.signature(tools.search_fonts).parameters.items()
        if key != "k"
    },
)
POOL = 100


def _matched(name):
    lib = tools.library()
    if name in lib.by_name:
        return lib.by_name[name]
    q = name.strip().lower()
    names, families = fontsim._name_index(lib.fonts)
    if q and (q in names or q in families):
        return fontsim.resolve(lib.fonts, q)
    return None


def exact(name):
    face = _matched(name)
    if face:
        return face
    suggestions = tools.find_font_names(name, 3)["matches"]
    hint = ", ".join(s["name"] for s in suggestions)
    raise LookupError(
        f"No exact face or family {name!r}."
        + (f" Suggestions: {hint}." if hint else " Check the name.")
    )


def _clarify(*names):
    found = {n: tools.find_font_names(n, 3) for n in names}
    other = {n: r["source_id"] for n, r in found.items() if r.get("source_id")}
    return {
        "status": "needs_clarification",
        "results": [],
        "notes": [
            "No exact visual reference. Use catalogue_fonts for the other versions or choose a measured reference."
            if other
            else "No exact match. Choose a listed face or supply a different reference."
        ],
        "suggestions": {n: [m["name"] for m in r["matches"]] for n, r in found.items()},
        **({"catalogue_sources": other} if other else {}),
    }


def validate_lines(lines):
    if not 1 <= len(lines) <= 10 or any(
        not t.strip() or len(t) > 250 or "\n" in t or "\r" in t for t in lines
    ):
        raise LookupError("Supply 1–10 individual lines of 1–250 characters each.")


def validate_tags(tags):
    if any(not re.fullmatch(r"[A-Za-z0-9]{4}", tag) for tag in tags):
        raise LookupError("Use four-character OpenType tags such as smcp or tnum.")


class TooLong(Exception):
    def __init__(self, face, widths):
        self.name = face["name"]
        self.widths = widths


class Unverified(Exception):
    """The file cannot provide the requested evidence."""


def open_font(face):
    try:
        if face.get("uid"):
            source = hb.Face(catalogue_store.read_source(face), face["face_index"])
        else:
            blob = hb.Blob.from_file_path(face["path"])
            source = hb.Face(blob, face["face_index"])
        if not source.glyph_count:
            raise Unverified("empty face")
        return hb.Font(source)
    except (OSError, RuntimeError, hb.HarfBuzzError) as exc:
        raise Unverified("unreadable file") from exc


def shape(font, text, features, *, digits=False):
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    if digits:
        buf.script = "Latn"
        buf.language = "en"
    hb.shape(font, buf, features)
    if not buf.glyph_infos or any(i.codepoint == 0 for i in buf.glyph_infos):
        raise Unverified("missing glyphs")
    return buf


def _signature(run):
    return [
        (g.codepoint, p.x_advance, p.y_advance, p.x_offset, p.y_offset)
        for g, p in zip(run.glyph_infos, run.glyph_positions, strict=True)
    ]


def measure(face, lines, tags, tabular, effects=()):
    """One shaping run per line, at the default instance. Never use fallback fonts."""
    font = open_font(face)
    features = dict.fromkeys(tags, True)
    proof = {}
    if tabular:
        for mode in ("tnum",) if "tnum" in features else ("default", "tnum"):
            opts = {**features, "kern": False}
            if mode == "tnum":
                opts["tnum"] = True
            run = shape(font, "0123456789", opts, digits=True)
            widths = [p.x_advance for p in run.glyph_positions]
            if len(widths) == 10 and min(widths) > 0 and len(set(widths)) == 1:
                proof["digits"] = dict(
                    mode=mode, advance_em=round(widths[0] / font.face.upem, 6)
                )
                if mode == "tnum":
                    features["tnum"] = True
                break
        else:
            raise Unverified("unequal digit advances")
    if lines:
        runs = [shape(font, t, features) for t in lines]
        widths = [
            sum(p.x_advance for p in b.glyph_positions) / font.face.upem for b in runs
        ]
        if min(widths) <= 0:
            raise Unverified("nonpositive line length")
        for tag in effects or ():
            # Require a change in an actual substitution or position, not just a table entry.
            off = {**features, tag: False}
            if all(
                _signature(b) == _signature(shape(font, t, off))
                for t, b in zip(lines, runs, strict=True)
            ):
                raise Unverified(f"{tag} has no effect on supplied lines")
        if effects:
            proof["effective"] = list(effects)
        proof["line_em"] = widths
    return proof


def _numeric(face, key):
    return float(tools.library().col(key)[tools.library().index(face)])


def _evidence(
    face, lines, tags, tabular, changes, holds, reference, min_pct, max_widths, effects
):
    proof = {"name": face["name"]}
    for key, word in changes.items():
        v = _numeric(face, key)
        start = reference[key]
        delta = v - start
        if (
            not math.isfinite(v)
            or (delta if word == "more" else -delta) <= 0
            or abs(delta) < abs(start) * min_pct / 100
        ):
            raise Unverified("change " + key)
        proof[key] = v
    for key, tol in holds.items():
        v = _numeric(face, key)
        if not math.isfinite(v) or abs(v - reference[key]) > tol:
            raise Unverified("hold " + key)
        proof[key] = v
    if lines or tabular:
        proof.update(measure(face, lines, tags, tabular, effects))
        if lines:
            if max_widths and any(
                v > lim for v, lim in zip(proof["line_em"], max_widths, strict=True)
            ):
                raise TooLong(face, proof["line_em"])
            proof["line_em"] = [round(x, 6) for x in proof["line_em"]]
    return proof


def _reason(face, refs, proof, opts):
    """One measured distinction. Avoid calling a soft preference a passed requirement."""
    details = []
    for key, label in (
        ("advance_no_em", "n/o advance"),
        ("stem_em", "stem thickness"),
        ("xh_ratio", "x-height / caps"),
    ):
        v = face["features"].get(key)
        if v is None or not math.isfinite(v):
            continue
        if len(refs) == 1:
            start = refs[0]["features"].get(key)
            if start and math.isfinite(start):
                details.append(
                    (abs(v / start - 1), f"{label} {100*(v/start-1):+.1f}% vs anchor")
                )
    for key in opts.get("targets", {}):
        value = face["features"].get(key)
        if key in proof and refs and isinstance(proof[key], (float, int)):
            return (
                f"{key} {proof[key]:.4g} vs anchor {refs[0]['features'].get(key,0):.4g}"
                if key in refs[0]["features"]
                else f"Verified {key} {proof[key]:.4g}"
            )
        if value is not None and math.isfinite(value):
            return f"{key} {value:.4g} (preference {opts['targets'][key]})"
    if opts.get("construction"):
        tags = face["tags"].get("construction", {})
        label = max(opts["construction"], key=lambda x: tags.get(x, 0))
        if tags.get(label, 0) >= fontsim.CONSTRUCTION_MIN:
            source = (
                "catalogue tag"
                if face["tags"].get("source") == "google"
                else "predicted"
            )
            return f"{label} · {source} ({tags[label]:.2f})"
    if details:
        details.sort(key=lambda item: item[0])
        return (
            f"{details[0][1]}, {details[-1][1]}" if len(details) > 1 else details[0][1]
        )
    if "digits" in proof:
        return f"Equal digit advances with {proof['digits']['mode']} settings"
    if "line_em" in proof:
        return f"Copy verified, longest line {max(proof['line_em']):.3f} em"
    value = face["features"].get("xh_ratio")
    if value and math.isfinite(value):
        return f"x-height {100*value:.1f}% of caps, weight class {face['weight_class']}"
    return f"Weight class {face['weight_class']}"


def shortlist(
    criteria: _Criteria | None = None,
    anchor: str | None = None,
    change: dict[tools.Feature, Literal["more", "less"]] | None = None,
    min_change_pct: float = 0,
    hold: dict[tools.Feature, float] | None = None,
    lines: list[str] | None = None,
    max_em: list[float] | None = None,
    tabular: bool = False,
    require_effect: list[str] | None = None,
    k: int = 3,
) -> dict:
    """Compact first choice for designer requests. criteria accepts search_fonts arguments except k.
    targets are soft. change enforces a direction from anchor and optional minimum percent.
    Use advance_no_em for general width, stem_em for thickness, white for spacing. hold maps
    features to absolute tolerances in their own units. lines checks shaped glyph coverage,
    max_em sets one advance limit per line, tabular tests equal digits (Latin, kerning off).
    OpenType criteria require declared tags. require_effect additionally checks that each
    supplied tag changes glyphs or positions on at least one line.
    script means handwriting. covers requires broad coverage. For exact copy just pass lines.
    For unmeasured faces or additional file versions, use catalogue_fonts. Extra checks apply to
    both returned members of a pair. Default instances, one shaping run per line. Checks up to 100.
    """
    try:
        opts = _Criteria.model_validate(criteria or {}).model_dump(exclude_none=True)
    except ValidationError as exc:
        raise LookupError(str(exc)) from exc
    if not 1 <= k <= 10 or not math.isfinite(min_change_pct) or min_change_pct < 0:
        raise LookupError("Use k from 1 to 10 and a nonnegative minimum change.")
    if lines is not None:
        validate_lines(lines)
    lines = lines or []
    if max_em is not None and (
        not lines
        or len(max_em) != len(lines)
        or not all(math.isfinite(x) and x > 0 for x in max_em)
    ):
        raise LookupError("Supply one positive max_em for each line.")
    if require_effect and not lines:
        raise LookupError("Provide sample lines for the requested OpenType effects.")
    tags = list(
        dict.fromkeys(opts.get("opentype_features", []) + (require_effect or []))
    )
    if tags:
        opts["opentype_features"] = tags
    validate_tags(tags)
    change, hold = change or {}, hold or {}
    if set(change) & set(hold) or any(
        not math.isfinite(t) or t < 0 for t in hold.values()
    ):
        raise LookupError(
            "Holds need nonnegative tolerances and cannot overlap changes."
        )
    if min_change_pct and not change:
        raise LookupError("min_change_pct requires a change.")
    if anchor is not None and opts.get("like"):
        raise LookupError("Use anchor or criteria.like, not both.")
    if anchor is not None:
        opts["like"] = [anchor]
    skipped = []
    for key in ("glyph_like", "pair_with"):
        if opts.get(key) and not (key == "pair_with" and opts[key] == "any"):
            match = _matched(opts[key])
            if not match:
                return _clarify(opts[key])
            opts[key] = match["name"]
    requested = list(opts.get("like", []))
    refs = []
    for n in opts.get("like", []):
        match = _matched(n)
        if match:
            refs.append(match)
        else:
            skipped.append(n)
    if skipped and (
        not refs or change or hold or (opts.get("glyph") and not opts.get("glyph_like"))
    ):
        return _clarify(*skipped)
    if refs:
        opts["like"] = [f["name"] for f in refs]
    if (change or hold) and len(refs) != 1:
        raise LookupError("Hard changes and holds require exactly one anchor.")
    reference = {key: _numeric(refs[0], key) for key in sorted(set(change) | set(hold))}
    for key, v in reference.items():
        if not math.isfinite(v) or (key in change and min_change_pct and v == 0):
            return {
                "status": "unverified",
                "results": [],
                "notes": [f"Cannot verify {key} against {refs[0]['name']}."],
            }
    filters = list(opts.get("filters", []))
    targets = dict(opts.get("targets", {}))
    for key, word in change.items():
        if key in targets and targets[key] != word:
            raise LookupError(f"Conflicting target and change for {key}.")
        targets[key] = word
        limit = (
            reference[key]
            + (1 if word == "more" else -1) * abs(reference[key]) * min_change_pct / 100
        )
        op = ">" if word == "more" else "<"
        filters.append(f"{key}{op}{'=' if min_change_pct else ''}{limit}")
    for key, tol in hold.items():
        filters.extend([f"{key}>={reference[key]-tol}", f"{key}<={reference[key]+tol}"])
    if change:
        opts["targets"] = targets
    if filters:
        opts["filters"] = filters
    verify_pool = lines or tabular or change or hold or (tags and opts.get("pair_with"))
    with tools.matching_text(lines) as mask:
        base = tools.search_fonts(**opts, k=POOL if verify_pool else k)
        diagnosis = []
        if not base["results"]:
            # One bounded counterfactual per requested constraint group, never a substitute result.
            for key in (
                "covers",
                "classes",
                "filters",
                "construction",
                "axes",
                "opentype_features",
                "style",
                "monospace",
                "text_face",
                "variable",
                "free",
                "category",
                "script",
                "exclude",
                "has_italics",
                "min_weights",
            ):
                if key not in opts:
                    continue
                other = {a: v for a, v in opts.items() if a != key}
                try:
                    alternative = tools.search_fonts(**other, k=1)
                except LookupError:
                    continue
                if alternative["results"]:
                    diagnosis.append(
                        dict(without=key, passing_faces=alternative["passed_filters"])
                    )
                if len(diagnosis) == 3:
                    break
    lib = tools.library()
    out = []
    rejected = collections.Counter()
    too_long = []
    store = catalogue_store.get(lib)

    def check(r):
        face = lib.by_name[r["name"]]
        if any(
            t not in face["caps"].get("gsub", []) + face["caps"].get("gpos", [])
            for t in tags
        ):
            raise Unverified("missing OpenType tag")
        proof = _evidence(
            face,
            lines,
            tags,
            tabular,
            change,
            hold,
            reference,
            min_change_pct,
            max_em,
            require_effect,
        )
        if store and face["id"] in store.ids:
            proof["source_id"] = store.ids[face["id"]]
        proof["why"] = _reason(face, refs, proof, opts)
        return proof

    for row in base["results"]:
        try:
            item = check(row)
            if "partner" in row:
                item["partner"] = check(row["partner"])
                item["pair_gap"] = row["proportion_gap"]
        except TooLong as exc:
            rejected["line too long"] += 1
            too_long.append(exc)
            continue
        except Unverified as exc:
            rejected[str(exc)] += 1
            continue
        values = {
            key: value["value"]
            for key, value in row["features"].items()
            if key not in item
        }
        if values:
            item["values"] = values
        if "glyph_similarity" in row:
            item["glyph_similarity"] = row["glyph_similarity"]
        out.append(item)
        if len(out) == k:
            break
    result = {
        "status": "ok" if len(out) == k else "partial" if out else "no_match_in_pool",
        "checked": sum(rejected.values()) + len(out),
        "results": out,
        "notes": base["notes"] + [f"Skipped {n!r} (no exact match)" for n in skipped],
    }
    if lines:
        result["coverage_filter"] = (
            "character index + shaping" if mask is not None else "shaping only"
        )
        if not base["results"] and mask is not None and not mask.any():
            result["notes"].append(
                "No measured face has the required characters. Try catalogue_fonts with the same lines."
            )
    if len(out) < k:
        if diagnosis:
            result["relaxation_preview"] = diagnosis
            result["notes"].append(
                "Passing counts are before final verification. No requirements were relaxed."
            )
        if too_long:

            def excess(m):
                return max(w / limit for w, limit in zip(m.widths, max_em, strict=True))

            miss = min(too_long, key=excess)
            result["width_near_miss"] = dict(
                name=miss.name,
                line_em=[round(w, 6) for w in miss.widths],
                extra_em=[
                    round(max(0, w - v), 6)
                    for w, v in zip(miss.widths, max_em, strict=True)
                ],
                uniform_increase_pct=round((excess(miss) - 1) * 100, 3),
            )
            result["notes"].append(
                "Width near miss is a rejected face from the checked pool."
            )
        if not lines and not result["notes"] and not out:
            result["notes"].append(
                "No verified candidate. Try fewer constraints or inspect other versions with catalogue_fonts."
            )
    if (
        not out
        and lines
        and store
        and not max_em
        and not tabular
        and not any(opts.values())
    ):
        # Preserve separation between visual matches and source-only text coverage.
        available = store.allowed(lines)
        if available.any():
            fallback = catalogue_store.catalogue_fonts(lines=lines, k=k)
            if fallback["results"]:
                result["catalogue_alternatives"] = [
                    {
                        key: r[key]
                        for key in ("source_id", "name", "line_em", "measured")
                    }
                    for r in fallback["results"]
                ]
                result["notes"].append(
                    "Separate catalogue choices verify the copy only. No similarity or style claim."
                )
    if rejected:
        result["rejected"] = dict(rejected)
    if refs:
        result["anchors"] = opts["like"]
        if any(r["italic"] for r in refs) and any(
            n.lower() == r["family"].lower() and r["italic"]
            for n in requested
            for r in refs
        ):
            result["notes"].append(
                "A family resolved to an italic or oblique face. Check the resolved anchors."
            )
    if reference:
        result["anchor_values"] = reference
    if targets:
        ix = fontsim.library_index(lib.fonts, lib.cols)
        thresholds = {
            key: ix.level(key, fontsim.LEVELS[word], base["levels"] == "reference set")
            for key, word in targets.items()
            if word in fontsim.LEVELS
        }
        if thresholds:
            result["target_basis"] = base["levels"]
            result["target_values"] = {
                k: v if math.isfinite(v) else None for k, v in thresholds.items()
            }
            for item in out:
                values = item.setdefault("values", {})
                for key in thresholds:
                    value = _numeric(lib.by_name[item["name"]], key)
                    values[key] = value if math.isfinite(value) else None
    if tags:
        result["tags"] = tags
    if opts.get("glyph"):
        result["glyph_like"] = base["query"]["like_glyph"]
    if opts.get("mood") or opts.get("construction") or opts.get("script"):
        result["notes"].append("Classification and mood may be predictions.")
    if len(out) < k and len(base["results"]) == POOL:
        result["notes"].append("Only the first 100 ranked candidates were checked.")
    return result


def fit_text(anchor: str, lines: list[str], min_saving_pct: float, k: int = 3) -> dict:
    """Find similar alternatives saving at least the requested percent on EVERY line.
    Uses default-instance HarfBuzz advances at equal point size, one shaping run per line.
    Skips missing glyphs. Does not measure ink overhang. Checks the first 100 candidates.
    """
    validate_lines(lines)
    if not 0 <= min_saving_pct < 100 or not 1 <= k <= 10:
        raise LookupError("Use 0 to <100 percent and k from 1 to 10.")
    face = _matched(anchor)
    if not face:
        return _clarify(anchor)
    try:
        ref = measure(face, lines, [], False)["line_em"]
    except Unverified as exc:
        return {
            "status": "unverified",
            "results": [],
            "notes": [f"Anchor {face['name']}: {exc}"],
        }
    with tools.matching_text(lines):
        got = tools.alternatives(face["name"], vary={"ink_n": "less"}, k=POOL)
    nearest = None
    selected = []
    rejected = collections.Counter()
    for r in got["results"]:
        try:
            widths = measure(tools.library().by_name[r["name"]], lines, [], False)[
                "line_em"
            ]
        except Unverified as exc:
            rejected[str(exc)] += 1
            continue
        saving = [100 * (1 - x / y) for x, y in zip(widths, ref, strict=True)]
        if min(saving) < min_saving_pct:
            if nearest is None or min(saving) > nearest[0]:
                nearest = (min(saving), r["name"])
            rejected["insufficient saving"] += 1
            continue
        selected.append(
            {"name": r["name"], "saving_pct": [round(v, 3) for v in saving]}
        )
        if len(selected) == k:
            break
    return {
        "status": "ok"
        if len(selected) == k
        else "partial"
        if selected
        else "no_match_in_pool",
        "anchor": face["name"],
        "required_pct": min_saving_pct,
        **(
            {
                "near_miss": dict(
                    name=nearest[1],
                    minimum_saving_pct=round(nearest[0], 3),
                    shortfall_points=round(min_saving_pct - nearest[0], 3),
                )
            }
            if nearest and len(selected) < k
            else {}
        ),
        "anchor_em": [round(x, 6) for x in ref],
        "checked": sum(rejected.values()) + len(selected),
        "rejected": dict(rejected),
        "notes": got["notes"],
        "results": selected,
    }
