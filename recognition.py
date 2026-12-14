"""Visual font retrieval. Only the selected pixels and transcription enter the scorer."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import re

import freetype
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict
from mcp.types import CallToolResult, ImageContent, TextContent

import fontsim as F
import tools
import recognition_index as index
import recognition_review
import recognition_geometry as geometry
import recognition_surface as surface
import recognition_text as typography
from recognition_text import _layout
import recognition_paragraph as paragraphs
import recognition_active as active
import recognition_variants as variants
from agent_tools import open_font, shape, Unverified
from specimens import _sheet


@dataclass
class Letter:
    char: str
    box: tuple
    ink: np.ndarray


def _mask(path, region):
    file = Path(path).expanduser()
    if not file.is_file():
        raise LookupError("Provide a readable local screenshot path.")
    try:
        with Image.open(file, formats=("PNG", "JPEG", "WEBP", "TIFF", "BMP")) as src:
            if src.width * src.height > 32_000_000:
                raise LookupError("Use a screenshot under 32 megapixels.")
            im = ImageOps.exif_transpose(src)
            if region is not None:
                if len(region) != 4 or not (
                    0 <= region[0] < region[2] <= im.width
                    and 0 <= region[1] < region[3] <= im.height
                ):
                    raise LookupError(
                        "region must be [left, top, right, bottom] in image pixels."
                    )
                im = im.crop(region)
            if im.width * im.height > 8_000_000 or min(im.size) < 8:
                raise LookupError(
                    "Select a single readable text line of at most 8 megapixels."
                )
            if "A" in im.getbands() or "transparency" in im.info:
                rgba = im.convert("RGBA")
                im = Image.new("RGB", rgba.size, "white")
                im.paste(rgba, mask=rgba.getchannel("A"))
            a = np.asarray(im.convert("L"), np.float32)
    except (OSError, Image.DecompressionBombError) as e:
        raise LookupError(
            "Cannot decode this screenshot. Use a local PNG, JPEG, WebP, TIFF or BMP."
        ) from e
    bg = np.median(np.r_[a[0], a[-1], a[:, 0], a[:, -1]])
    delta = np.abs(a - bg)
    level = np.percentile(delta, 99.8)
    if level < 20:
        raise LookupError(
            "Not enough contrast. Select the lettering with a little background on every side."
        )
    return np.clip(delta * (255 / level), 0, 255).astype("u1")


def _runs(active):
    return (
        np.flatnonzero(np.diff(np.r_[False, active, False].astype(int)))
        .reshape(-1, 2)
        .tolist()
    )


def extract(image_path, text, region=None, cuts=None):
    if not re.fullmatch(r"[A-Za-z0-9 ]{1,64}", text) or not text.strip():
        raise LookupError(
            "Transcribe one line of Latin A–Z, a–z, digits and spaces, at most 64 characters."
        )
    chars = text.replace(" ", "")
    m = _mask(image_path, region)
    binary = m >= 128
    x0, y0 = region[:2] if region else (0, 0)
    groups = _runs(binary.any(0))
    method = "columns"
    if cuts is not None:
        edges = [0] + [x - x0 for x in cuts] + [m.shape[1]]
        if len(edges) != len(chars) + 1 or min(np.diff(edges)) <= 0:
            raise LookupError(
                "Give one increasing x cut between each adjacent pair of visible letters, in original image pixels."
            )
        groups = list(zip(edges, edges[1:]))
        method = "manual"
    elif len(groups) < len(chars):
        # Separate overhanging forms by the narrowest vertical ink bridges.
        method = "estimated"
        projection = binary.sum(0)
        height = int(binary.any(1).sum())
        pad = max(3, round(0.20 * height))
        while len(groups) < len(chars):
            choices = []
            for j, (a, b) in enumerate(groups):
                if b - a <= 2 * pad:
                    continue
                x = a + pad + int(projection[a + pad : b - pad].argmin())
                choices.append((projection[x] / min(b - a, height), j, x))
            if not choices or min(choices)[0] > 0.32:
                break
            _, j, x = min(choices)
            a, b = groups[j]
            groups[j : j + 1] = [(a, x), (x, b)]
    if len(groups) != len(chars):
        raise LookupError(
            f"Found {len(groups)} ink groups for {len(chars)} letters. Check transcription, select a shorter run or supply cuts."
        )
    letters = []
    for c, (a, b) in zip(chars, groups):
        ys, xs = np.nonzero(binary[:, a:b])
        if not len(ys):
            raise LookupError("An empty segment was selected. Check the cuts.")
        top, bot = int(ys.min()), int(ys.max()) + 1
        left, right = int(xs.min()) + a, int(xs.max()) + a + 1
        if bot - top < 5 or right - left < 1:
            raise LookupError(
                "A segment is too small. Check the crop or use a larger image."
            )
        letters.append(
            Letter(
                c, (x0 + left, y0 + top, x0 + right, y0 + bot), m[top:bot, left:right]
            )
        )
    return letters, method


def _database():
    lib = tools.library()
    if not hasattr(lib, "screen_rows"):
        lib.screen_rows = [
            lib.by_id[i] for (i,) in lib.db.execute("select id from fonts order by id")
        ]
    if not hasattr(lib, "screen_data"):
        try:
            path = index.build(F.DB_PATH, 8)
            lib.screen_data = index.load(path, len(lib.screen_rows))
        except (ValueError, OSError, RuntimeError) as exc:
            raise LookupError(
                f"Cannot prepare the local screenshot index: {exc}"
            ) from exc
    return lib.screen_rows, lib.screen_data


def _coarse(letter, a):
    h, w = letter.ink.shape
    widths, heights = a["box"][:, :2].astype(np.float32).T
    ok = heights > 0
    heights = np.maximum(heights, 1)
    q = (
        np.asarray(
            Image.fromarray(letter.ink).resize(
                (index.SIDE, index.SIDE), Image.Resampling.BOX
            ),
            np.float32,
        ).ravel()
        / 255
    )
    x = a["image"].reshape(len(a), index.SIDE**2).astype(np.float32) / 255
    error = np.abs(x - q)
    diff = error.sum(1)
    ink = x.sum(1) + q.sum()
    fg = 1 - diff / np.maximum(ink, 1e-6)
    bg = 1 - diff / np.maximum(2 * q.size - ink, 1e-6)
    aspect = np.exp(-np.abs(np.log(np.maximum(widths, 1) * h / (w * heights))) * 1.7)
    score = 0.59 * fg + 0.16 * bg + 0.25 * aspect
    if q.mean() > 0.6:
        # For display weights a small corner cut can matter more than the mass of a stem.
        e = error.reshape(len(a), 4, 4, 4, 4)
        corners = e[:, ::3, :, ::3, :].mean((1, 2, 3, 4))
        score -= 0.35 * corners
    return np.where(ok, score, -np.inf), np.log(heights / h)


def _proposals(letters, data, variants=None):
    # Default faces followed by the recipe list. Only substitute a stylistic set
    # where it changes a letter in this query. All settings share the same scale.
    count = data.shape[1]
    n = count + (len(variants.meta) if variants else 0)
    total = np.zeros(n, np.float32)
    logs = []
    active = np.zeros(n, bool)
    active[:count] = True
    if variants:
        active[count + variants.variable] = True
    for letter in letters:
        pos = index.CHARS.index(letter.char)
        score, ratio = _coarse(letter, data[pos])
        if variants:
            score = np.r_[score, score[variants.parent]]
            ratio = np.r_[ratio, ratio[variants.parent]]
            if len(variants.variable):
                loc = count + variants.variable
                score[loc], ratio[loc] = _coarse(letter, variants.samples[pos])
            edits = variants.changes[letter.char]
            if len(edits):
                loc = count + edits["owner"]
                score[loc], ratio[loc] = _coarse(letter, edits["glyph"])
                active[loc] = True
        total += score
        logs.append(ratio)
    return total / len(letters) - 0.32 * np.std(logs, axis=0), active


def _rough(letters, data):
    return _proposals(letters, data)[0]


def _scale(ink, size):
    return (
        np.asarray(
            Image.fromarray(ink).resize(size, Image.Resampling.BILINEAR), np.float32
        )
        / 255
    )


def _compare(a, b):
    # The two bitmaps share a common font scale. Include ink outside the intersection.
    h, w = np.minimum(a.shape, b.shape)

    def centre(im):
        y, x = (np.array(im.shape) - [h, w]) // 2
        return im[y : y + h, x : x + w]

    overlap = 2 * np.minimum(centre(a), centre(b)).sum() / max(a.sum() + b.sum(), 1e-6)
    # Measure counter and exterior shape as well. This prevents a nearly black
    # rectangle from being a perfect match for every heavy geometric letter.
    norm = np.asarray(
        Image.fromarray(b).resize((a.shape[1], a.shape[0]), Image.Resampling.BILINEAR)
    )
    error = np.abs(a - norm).sum()
    white = 2 * a.size - a.sum() - norm.sum()
    negative = 1 - error / max(white, 1e-4)
    return float(np.clip(overlap, 0, 1)), float(np.clip(negative, 0, 1))


def ink_fit(target, boxes, upem):
    """Set the replacement to the visible width, independent of source point size."""
    if not len(boxes):
        return None
    w, h = np.ptp(boxes, axis=0)
    ref_w, ref_h = np.ptp(target, axis=0)
    if min(w, h, ref_w, ref_h) <= 0:
        return None
    scale = ref_w / w
    return dict(
        size_px=round(float(scale * upem), 3),
        height_change_pct=round(float(100 * (scale * h / ref_h - 1)), 2),
    )


@dataclass
class Line:
    text: str
    letters: list
    method: str

    def __post_init__(self):
        self.height = max(g.ink.shape[0] for g in self.letters)
        ratio = min(1, 128 / self.height)
        unique = list({g.char: g for g in reversed(self.letters)}.values())
        self.unique = sorted(unique, key=lambda g: -g.ink.size)[:14]
        self.queries = {
            g.char: _scale(
                g.ink,
                (
                    max(1, round(g.ink.shape[1] * ratio)),
                    max(1, round(g.ink.shape[0] * ratio)),
                ),
            )
            for g in self.unique
        }
        self.profiles = {c: geometry.profile(q) for c, q in self.queries.items()}
        self.target = np.array([g.box for g in self.letters], float).reshape(-1, 2)
        self.target -= self.target.mean(0)
        self.style = surface.Style(self.unique, self.text, self.target)

    def compare(self, font, run, bitmaps):
        factor = float(
            np.median(
                [q.shape[0] / bitmaps[c].shape[0] for c, q in self.queries.items()]
            )
        )
        pairs = {}
        details = {}
        matches = interiors = count = 0
        for c, q in self.queries.items():
            b = bitmaps[c]
            dims = tuple(max(1, min(1024, round(i * factor))) for i in b.shape[::-1])
            pairs[c] = _compare(q, _scale(b, dims))
            other = geometry.profile(b.astype(np.float32) / 255)
            source = self.profiles[c]
            details[c] = geometry.agreement(source, other)
            matches += sum(a == b for a, b in zip(source.corners, other.corners))
            if source.inner not in ("complex", "unclassified"):
                count += 1
                interiors += int(source.inner == other.inner)
        overlap, negative = np.mean(list(pairs.values()), axis=0)
        error, boxes = _layout(font, run, self.target)
        cost = self.style.compare(bitmaps, boxes, self.text)
        layout = np.exp(-4 * error / self.height) if error is not None else overlap
        score = 0.71 * overlap + 0.16 * negative + 0.13 * layout
        construction = float(np.mean(list(details.values())))
        # Coarse construction matters most for dense silhouettes.
        mix = (
            0.30
            if np.mean([p.density for p in self.profiles.values()]) > 0.60
            else 0.09
        )
        adjusted = score + mix * (construction - score)
        return dict(
            score=float(
                max(0, adjusted - (self.style.penalty(cost) if cost is not None else 0))
            ),
            style_cost=cost,
            width_fit=ink_fit(self.target, boxes, font.face.upem),
            legacy=float(score),
            construction=construction,
            corners=[matches, len(details) * 4],
            interiors=[interiors, count],
            ink=float(overlap),
            error=error,
            weak=min(pairs, key=lambda c: pairs[c][0]),
        )


def _evaluate(face, lines, axes, features):
    font = open_font(face)
    ft = freetype.Face(face["path"], index=face["face_index"])
    ft.set_pixel_sizes(0, 192)
    if axes:
        variants.apply(ft, axes, face["caps"]["axes"])
        font.set_variations(axes)
    # Shape the complete run. Do not credit a feature which did nothing, or
    # pretend an inseparable contextual substitution is an isolated alternate.
    bitmaps = {}
    per = []
    changed = False
    for line in lines:
        run = shape(font, line.text, features)
        if features:
            base = shape(font, line.text, {})
            changed |= [g.codepoint for g in run.glyph_infos] != [
                g.codepoint for g in base.glyph_infos
            ]
        glyphs = {g.cluster: g.codepoint for g in run.glyph_infos}
        bychar = {}
        for p, c in enumerate(line.text):
            if c in line.queries:
                gid = glyphs.get(p)
                if not gid or len(glyphs) != len(line.text):
                    if features:
                        raise Unverified("contextual alternate")
                    gid = ft.get_char_index(ord(c))
                if gid not in bitmaps:
                    im = index.glyph_bitmap(ft, gid)
                    if im is None:
                        raise Unverified("missing glyph")
                    ys, xs = np.nonzero(im >= 128)
                    if not len(xs):
                        raise Unverified("no ink")
                    bitmaps[gid] = im[
                        ys.min() : ys.max() + 1, xs.min() : xs.max() + 1
                    ].copy()
                bychar.setdefault(c, bitmaps[gid])
        per.append(line.compare(font, run, bychar))
    if features and not changed:
        raise Unverified("inactive alternate")
    return per


def rank(
    lines,
    exclude=(),
    include_trials=False,
    limit=200,
    settings=True,
    validation_text=None,
    preference_ranking=False,
):
    faces, data = _database()
    lib = tools.library()
    if settings and not hasattr(lib, "variants"):
        try:
            lib.variants = variants.load(F.DB_PATH)
        except (OSError, ValueError, RuntimeError) as exc:
            raise LookupError(f"Cannot prepare font settings: {exc}") from exc
    extra = lib.variants if settings else None
    coarse = [_proposals(line.unique, data, extra) for line in lines]
    scores = np.mean([score for score, _ in coarse], axis=0)
    scores[~np.logical_or.reduce([active for _, active in coarse])] = -np.inf
    excluded = {F.name_root(x) for x in exclude}
    results = []
    checked = skipped = 0
    best_by_face = {}
    counts = {}

    def evaluate(j, axes, features):
        nonlocal checked, skipped
        face = faces[j]
        checked += 1
        try:
            per = _evaluate(face, lines, axes, features)
        except (freetype.FT_Exception, OSError, Unverified, ValueError, RuntimeError):
            skipped += 1
            return
        score = float(np.mean([p["score"] for p in per]))
        # Prefer the unmodified font when a setting makes no measurable improvement.
        old = best_by_face.get(j)
        if old is not None and (
            score < old["score"] or (score == old["score"] and (features or axes))
        ):
            return
        trial = bool(F.TRIAL.search(face["name"] + " " + face["family"]))
        best_by_face[j] = dict(
            face=face,
            score=score,
            per=per,
            trial=trial,
            idx=j,
            axes=axes,
            features=features,
        )

    # Do not let many settings for one family crowd out the ordinary matches.
    n = len(faces)
    for start, end, budget in [(0, n, limit), (n, len(scores), limit // 2)]:
        taken = 0
        for p in np.argsort(-scores[start:end], kind="stable") + start:
            if taken >= budget or not np.isfinite(scores[p]):
                break
            if p < n:
                j, axes, tag = int(p), {}, ""
            else:
                j, axes, tag, _ = extra.meta[p - n]
            face = faces[j]
            if F.family_root(face) in excluded or F.HIDDEN.search(face["name"]):
                continue
            if not include_trials and F.TRIAL.search(
                face["name"] + " " + face["family"]
            ):
                continue
            if counts.get(j, 0) >= 4:
                continue
            evaluate(j, axes, {tag: True} if tag else {})
            counts[j] = counts.get(j, 0) + 1
            taken += 1
    # Let a distinctive surface reach the final round even if the exact ink
    # position does not resemble any clean face. The bank honors filtered row IDs.
    emphasis = max(max(line.style.texture, line.style.irregular) for line in lines)
    if emphasis > 0.10:
        if not hasattr(lib, "surface_data"):
            try:
                lib.surface_data = surface.load(F.DB_PATH, faces)
            except (ValueError, OSError, RuntimeError) as exc:
                raise LookupError(f"Cannot prepare the surface index: {exc}") from exc
        distance = np.mean(
            [line.style.recall(lib.surface_data) for line in lines], axis=0
        )
        priority = scores[:n] - (0.6 + emphasis * 0.85) * distance
        added = 0
        for j in np.argsort(-priority, kind="stable"):
            if not np.isfinite(priority[j]) or added >= min(limit, 76):
                break
            if j in best_by_face:
                continue
            face = faces[j]
            if F.family_root(face) in excluded or F.HIDDEN.search(face["name"]):
                continue
            if not include_trials and F.TRIAL.search(
                face["name"] + " " + face["family"]
            ):
                continue
            evaluate(int(j), {}, {})
            added += 1
    ranked = sorted(best_by_face.values(), key=lambda r: -r["score"])
    word = validation_text or surface.challenge([line.text for line in lines])
    results = []
    for r in ranked:
        if (
            len(results) >= 32
            and len({F.family_root(v["face"]) for v in results}) >= 12
        ):
            break
        try:
            cost, advance = surface.check_word(
                r["face"], r["axes"], r["features"], word, lines
            )
        except (freetype.FT_Exception, OSError, Unverified, ValueError, RuntimeError):
            skipped += 1
            continue
        r["score"] = max(0, r["score"] - (0.035 + 0.13 * emphasis) * cost)
        r["validation"] = {
            "word": word,
            "coverage": True,
            "style_drift": round(cost, 4),
            "advance_em": advance,
        }
        fit = r["per"][0]["width_fit"]
        if fit:
            r["validation"]["fitted_advance_px"] = round(advance * fit["size_px"], 2)
        results.append(r)
    results.sort(key=lambda r: -r["score"])
    typography.rerank(lines, results, apply=preference_ranking)
    return results, checked, skipped


def _same_drawing(a, b):
    # The sample may hide a difference. Require close agreement over the alphabet.
    ok = (a["box"][:, 0] > 0) & (b["box"][:, 0] > 0)
    if ok.sum() < 30:
        return False
    dims = np.abs(a["box"][ok].astype(float) - b["box"][ok]).mean()
    if dims > 1.0:
        return False
    return np.abs(a["image"][ok].astype(float) - b["image"][ok]).mean() < 255 * 0.006


def select(results, k):
    _, data = _database()
    chosen = []
    roots = set()
    for r in results:
        f = r["face"]
        root = F.family_root(f)
        if root in roots:
            continue
        roots.add(root)
        if any(_same_drawing(data[:, r["idx"]], data[:, x["idx"]]) for x in chosen):
            continue
        chosen.append(r)
        if len(chosen) == k:
            break
    return chosen


def _evidence(per):
    return dict(
        width_fit=per["width_fit"],
        style_difference=None
        if per["style_cost"] is None
        else dict(
            zip(
                ("texture", "structure", "strokes", "irregularity"),
                np.round(per["style_cost"], 4).tolist(),
            )
        ),
        construction=round(per["construction"], 4),
        corner_agreement=per["corners"],
        interior_agreement=per["interiors"],
        ink_overlap=round(per["ink"], 4),
        edge_rms_px=round(per["error"], 2) if per["error"] is not None else None,
        weakest_letter=per["weak"],
    )


def verdict(lines, results):
    if not results:
        return "no_candidates"
    sufficiently_clear = all(
        line.height >= 30 and line.method != "estimated" for line in lines
    )
    if (
        sufficiently_clear
        and len(results) >= 2
        and len(set().union(*(line.queries for line in lines))) >= 4
    ):
        if all(
            p["score"] >= 0.93
            and p["ink"] >= 0.93
            and p["error"] is not None
            and p["error"] <= max(1.25, 0.012 * line.height)
            for line, p in zip(lines, results[0]["per"], strict=True)
        ):
            return (
                "strong_visual_match"
                if results[0]["score"] - results[1]["score"] >= 0.02
                else "ambiguous"
            )
    return "alternatives_only"


def analyze(
    image_path,
    text,
    region=None,
    cuts=None,
    k=5,
    exclude=None,
    include_trials=False,
    second=None,
    validation_text=None,
    paragraph=None,
    column_width_px=None,
    preference_ranking=False,
    available_glyphs=None,
    paragraph_ranking=False,
    glyph_strategy="contrast",
):
    if preference_ranking and not typography.MODEL.is_file():
        raise LookupError("No local preference weights. Leave preference_ranking off to use visual similarity.")
    active.validate_pool(available_glyphs)
    if glyph_strategy not in ("contrast", "representative", "off"):
        raise LookupError("Use contrast, representative or off for glyph_strategy.")
    paragraphs.validate(paragraph, column_width_px)
    if paragraph_ranking and (
        not paragraph or len([x for x in paragraph.splitlines() if x.strip()]) < 2
    ):
        raise LookupError(
            "For paragraph_ranking, include the observed line breaks in paragraph."
        )
    if validation_text is not None and (
        not re.fullmatch(r"[A-Za-z0-9 ]{1,64}", validation_text)
        or not validation_text.strip()
    ):
        raise LookupError(
            "Use up to 64 Latin letters, digits and spaces as the validation text."
        )
    if not 1 <= k <= 8:
        raise LookupError("k must be 1 to 8")
    lines = [Line(text, *extract(image_path, text, region, cuts))]
    if second is not None:
        lines.append(
            Line(
                second.text,
                *extract(second.image_path, second.text, second.region, second.cuts),
            )
        )
    results, checked, skipped = rank(
        lines,
        exclude or [],
        include_trials,
        validation_text=validation_text,
        preference_ranking=preference_ranking,
    )
    follow = second is None and glyph_strategy != "off"
    candidates = select(results, max(k, 5) if follow or paragraph_ranking else k)
    proposal = (
        active.suggest(text, candidates, available_glyphs, glyph_strategy)
        if follow
        else None
    )
    if not paragraph_ranking:
        candidates = candidates[:k]
    summary = []
    for r in candidates:
        f = r["face"]
        row = dict(
            name=f["name"],
            family=f["family"],
            validation=r["validation"],
            similarity=round(r["score"], 4),
            **_evidence(r["per"][0]),
        )
        if "text_evidence" in r:
            row["text_difference"] = r["text_evidence"]
        if paragraph:
            row["paragraph"] = paragraphs.measure(
                r, paragraph, column_width_px, row["width_fit"]
            )
        if r["axes"]:
            row["axes"] = r["axes"]
        if r["features"]:
            row["features"] = list(r["features"])
        if second is not None:
            row["second"] = _evidence(r["per"][1])
        if r["trial"]:
            row["trial"] = True
        summary.append(row)

    if paragraph_ranking:
        order = paragraphs.rank_by_breaks(summary)[:k]
        summary = [dict(summary[i], visual_rank=i + 1) for i in order]
        candidates = [candidates[i] for i in order]

    def info(line):
        return dict(
            text=line.text,
            surface=line.style.evidence() if line.style.valid else None,
            segmentation=line.method,
            boxes=[g.box for g in line.letters],
            construction={c: p.labels() for c, p in line.profiles.items()},
        )

    report = dict(
        status=verdict(lines, results),
        **info(lines[0]),
        ranking="paragraph"
        if paragraph_ranking
        else "preference"
        if preference_ranking and any("text_evidence" in r for r in results)
        else "visual",
        validation_mode="supplied" if validation_text is not None else "automatic",
        checked=checked,
        skipped=skipped,
        results=summary,
        note="Similarity is not a probability. Sampled settings. The original may be absent.",
    )
    if proposal:
        report["follow_up"] = proposal
    if summary:
        report["confidence"] = active.confidence(
            text,
            lines[0].height,
            summary[0]["ink_overlap"],
            default=(
                not paragraph_ranking
                and not preference_ranking
                and second is None
                and validation_text is None
                and lines[0].method == "columns"
                and not include_trials
            ),
        )
    if paragraph_ranking and summary and summary[0]["visual_rank"] != 1:
        report["status"] = "alternatives_only"
    if second is not None:
        report["second"] = info(lines[1])
    if any(line.method == "estimated" for line in lines):
        report["note"] += " Verify estimated letter boundaries or supply cuts."
    return report, candidates


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_path: str
    text: str
    region: list[int] | None = None
    cuts: list[int] | None = None


def recognize_font(
    image_path: str,
    text: str,
    region: list[int] | None = None,
    cuts: list[int] | None = None,
    k: int = 5,
    exclude: list[str] | None = None,
    include_trials: bool = False,
    preview: bool = True,
    second: Sample | None = None,
    review: bool = False,
    validation_text: str | None = None,
    paragraph: str | None = None,
    column_width_px: float | None = None,
    preference_ranking: bool = False,
    available_glyphs: str | None = None,
    paragraph_ranking: bool = False,
    glyph_strategy: Literal["contrast", "representative", "off"] = "contrast",
) -> CallToolResult:
    """Find local visual alternatives for screenshot text. Transcribe a single line exactly
    (A-Z, a-z, digits, spaces). Supply a local path and region [left,top,right,bottom]
    in original pixels to omit captions. Optional cuts are absolute x coordinates between
    adjacent letters, ignoring spaces. second adds another line from the same face.
    exclude omits family roots. Searches variable cuts and stylistic alternates.
    validation_text checks other copy for glyph coverage and style stability, using an
    automatic word by default. Supply copy to receive a separate specimen and its advance in em.
    width_fit estimates the size in screenshot pixels to match the visible ink width
    and reports the resulting height change. Tracking and cropping affect this estimate.
    This does not compare to unseen source glyphs. For a paragraph fit check, supply
    paragraph (up to 600 printable ASCII characters) and column_width_px at screenshot
    scale. Include observed line breaks to compare wrapping. Paragraphs are measured
    after selection. text_difference includes an unseen-letter consensus estimate.
    The default preserves the strongest visual hit. Set preference_ranking=true to
    try experimental text rankings for a broader shortlist during visual review.
    follow_up suggests letters that distinguish the finalists. Optionally restrict them
    with available_glyphs (case-sensitive Latin letters). glyph_strategy can be contrast
    (maximise disagreement), representative (experimental alphabet coverage), or off.
    Suggestions are experimental. Supply a real additional crop as
    second. Historical confidence concerns visual substitution on a single text word.
    With observed breaks and width, paragraph_ranking=true favours matching line endings
    among at least five finalists while keeping the original visual scores.
    For visual reranking use review=true with k=5 to 8. This returns anonymous samples
    and the cropped reference instead of scores. Then call rank_font_matches. Top rank
    is not proof of identity. The first call builds a local screenshot index."""
    report, candidates = analyze(
        image_path,
        text,
        region,
        cuts,
        k,
        exclude,
        include_trials,
        second,
        validation_text,
        paragraph,
        column_width_px,
        preference_ranking,
        available_glyphs,
        paragraph_ranking,
        glyph_strategy,
    )
    if review and candidates:

        def reference(path, rect, info):
            a = _mask(path, rect)
            left, top = rect[:2] if rect else (0, 0)
            boxes = info["boxes"]
            x = min(b[0] for b in boxes) - left
            y = min(b[1] for b in boxes) - top
            right = max(b[2] for b in boxes) - left
            bottom = max(b[3] for b in boxes) - top
            return Image.fromarray(255 - a[y:bottom, x:right])

        sources = [reference(image_path, region, report)]
        if second:
            sources.append(
                reference(second.image_path, second.region, report["second"])
            )
        return recognition_review.start(report, candidates, sources)
    parts = []
    if preview and candidates:
        rows = [(str(j), r["face"]) for j, r in enumerate(candidates, 1)]
        samples = [text, second.text] if second else [text]
        if validation_text:
            samples.append(validation_text)
        for sample in samples:
            try:
                png = _sheet(
                    rows,
                    sample,
                    {},
                    min(70, max(14, round(1950 / len(sample)))),
                    recipes={str(i): r for i, r in enumerate(candidates, 1)},
                )
                parts.append(ImageContent(data=png, mimeType="image/png"))
            except LookupError:
                report["preview_note"] = (
                    "Try a shorter transcription to render the comparison."
                )
    return CallToolResult(
        content=[TextContent(text=json.dumps(report, ensure_ascii=False)), *parts]
    )
