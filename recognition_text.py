"""Late-stage text evidence. Only the query bitmap and eligible candidate files are visible."""

from dataclasses import dataclass
from pathlib import Path
import json
import string

import cv2 as cv
import freetype
import numpy as np

from agent_tools import Unverified, open_font, shape
import recognition_index as index
import recognition_variants as variants

METRICS = (
    "previous",
    "outline",
    "aperture",
    "bowl",
    "modulation",
    "terminal",
    "junction",
    "proportion",
    "colour",
    "spacing",
    "alphabet",
    "rhythm",
)
ALPHABET = string.ascii_letters
MODEL = Path(__file__).with_name("recognition_weights.json")


def settings(face, axes, px):
    font = open_font(face)
    ft = freetype.Face(face["path"], index=face["face_index"])
    ft.set_pixel_sizes(0, px)
    if axes:
        font.set_variations(axes)
        variants.apply(ft, axes, face["caps"]["axes"])
    return font, ft


def cut(ink):
    xy = cv.findNonZero(cv.threshold(ink, 127, 255, cv.THRESH_BINARY)[1])
    if xy is None:
        raise Unverified("empty letter")
    x, y, w, h = cv.boundingRect(xy)
    return ink[y : y + h, x : x + w]


def local(ink):
    """Spatial summaries on tight, size-independent letter crops."""
    a = cv.resize(ink, (48, 48), interpolation=cv.INTER_AREA).astype(np.float32) / 255
    m = (a >= 0.5).astype("uint8")
    # Separate bowls from white space that escapes to the page through an aperture.
    white = np.pad(1 - m, 1, constant_values=1)
    cv.floodFill(white, None, (0, 0), 2, flags=4)
    enclosed = white[1:-1, 1:-1] == 1
    outside = white[1:-1, 1:-1] == 2

    # Open negative space between ink on opposite sides, in either orientation.
    def between(axis):
        return np.maximum.accumulate(m, axis=axis) & np.flip(
            np.maximum.accumulate(np.flip(m, axis), axis=axis), axis
        )

    bay = outside & ((between(0) | between(1)) > 0)
    rim = np.pad(m, 1)
    width = cv.distanceTransform(rim, cv.DIST_L2, 3)[1:-1, 1:-1]
    # Count white-to-black runs around small square rings. Three or more branches
    # are evidence of a join. One run near the perimeter captures terminal shape.
    runs = np.zeros_like(a)
    for r in (4, 8):
        v = np.pad(m, r)
        points = (
            [(t, -r) for t in range(-r, r)]
            + [(r, t) for t in range(-r, r)]
            + [(t, r) for t in range(r, -r, -1)]
            + [(-r, t) for t in range(r, -r, -1)]
        )
        ring = np.stack(
            [v[y + r : y + r + 48, x + r : x + r + 48] for x, y in points[::2]]
        )
        n = np.count_nonzero(np.diff(ring, axis=0, prepend=ring[-1:]), axis=0) // 2
        runs += m * (n >= 3)

    def grid(x):
        return cv.resize(x.astype(np.float32), (8, 8), interpolation=cv.INTER_AREA)

    edges = np.r_[a[:8].ravel(), a[-8:].ravel(), a[:, :8].ravel(), a[:, -8:].ravel()]
    return (
        cv.GaussianBlur(a, (5, 5), 1.0),
        grid(bay),
        grid(enclosed),
        grid(width),
        edges,
        grid(runs),
    )


@dataclass
class Reference:
    line: object
    fields: dict


def references(lines):
    return [
        Reference(line, {g.char: local(g.ink) for g in line.unique}) for line in lines
    ]


def gaps(boxes):
    boxes = boxes.reshape(-1, 4)
    return (boxes[1:, 0] - boxes[:-1, 2]) / max(1, np.ptp(boxes[:, [1, 3]]))


def _layout(font, run, target):
    points = []
    pen = 0
    for info, pos in zip(run.glyph_infos, run.glyph_positions):
        box = font.get_glyph_extents(info.codepoint)
        if box and box.width and box.height:
            x = pen + pos.x_offset + box.x_bearing
            y = -pos.y_offset - box.y_bearing
            points.extend([(x, y), (x + box.width, y - box.height)])
        pen += pos.x_advance
    if len(points) != len(target):
        return None, np.zeros((0, 2))
    pts = np.array(points, dtype=float)
    pts -= pts.mean(0)
    scale = np.sum(pts * target) / max(np.sum(pts * pts), 1)
    err = pts * scale - target
    return float(np.sqrt(np.mean(err**2))), pts


def observed(ref, font, ft, tags):
    line = ref.line
    run = shape(font, line.text, tags)
    _, boxes = _layout(font, run, line.target)
    shaped = {g.cluster: g.codepoint for g in run.glyph_infos}
    errors = []
    aspects = []
    densities = []
    for ch, fields in ref.fields.items():
        gid = (
            shaped.get(line.text.index(ch))
            if len(shaped) == len(line.text)
            else ft.get_char_index(ord(ch))
        )
        im = index.glyph_bitmap(ft, gid)
        if im is None:
            raise Unverified("no ink")
        b = cut(im)
        a = line.queries[ch]
        other = local(b)
        errors.append(
            [
                cv.norm(x, y, cv.NORM_L1) / x.size
                for x, y in zip(fields, other, strict=True)
            ]
        )
        aspects.append(
            abs(np.log((a.shape[1] * b.shape[0]) / (a.shape[0] * b.shape[1])))
        )
        densities.append(float(a.mean() - b.mean() / 255))
    spacing = (
        float(np.mean(np.abs(gaps(boxes) - gaps(line.target))))
        if len(boxes) > 2
        else 0.1
    )
    # Reward close typical letters and resist one conspicuous mismatch.
    e = np.array(errors)
    return [
        *(0.72 * e.mean(0) + 0.28 * e.max(0)),
        np.mean(aspects),
        0.6 * abs(np.mean(densities)) + 0.4 * np.mean(np.abs(densities)),
        spacing,
    ]


def repertoire(font, ft, tags, chars):
    """Render unseen letters at the candidate's actual settings. No font fallback."""
    # Space separators keep ligatures from consuming isolated probes.
    word = " ".join(chars)
    try:
        run = shape(font, word, tags)
    except Unverified:
        return None
    if len(run.glyph_infos) != len(word):
        return None
    small = []
    widths = []
    for g, pos in zip(run.glyph_infos[::2], run.glyph_positions[::2]):
        m = index.glyph_bitmap(ft, g.codepoint)
        if m is None:
            return None
        b = cut(m)
        h, w = b.shape
        small.append(cv.resize(b, (14, 14), interpolation=cv.INTER_AREA))
        widths.append([h, w, pos.x_advance * 160 / font.face.upem])
    dims = np.array(widths)
    dims /= max(1, np.median(dims[:, 0]))
    return np.array(small, np.float32) / 255, dims


def measurements(refs, choices):
    # Compare unseen drawings against the robust centre of plausible alternatives,
    # never a target from an unrestricted search. Count each family once.
    from fontsim import family_root

    seen = set("".join(r.line.text for r in refs).lower())
    chars = "".join(c for c in ALPHABET if c.lower() not in seen)
    features = []
    samples = []
    for choice in choices:
        try:
            font, ft = settings(choice["face"], choice["axes"], 160)
            tags = choice["features"]
            vals = np.mean([observed(r, font, ft, tags) for r in refs], axis=0)
            sample = repertoire(font, ft, tags, chars) if len(chars) >= 8 else None
        except (
            Unverified,
            OSError,
            ValueError,
            RuntimeError,
            freetype.FT_Exception,
            cv.error,
        ):
            vals = None
            sample = None
        features.append(vals)
        samples.append(sample)
    distinct = {}
    for i, row in enumerate(choices):
        if samples[i] is not None:
            distinct.setdefault(family_root(row["face"]), i)
    center = None
    if len(distinct) >= 3:
        top = sorted(distinct.values(), key=lambda i: -choices[i]["score"])[:12]
        center = [np.median([samples[i][j] for i in top], axis=0) for j in range(2)]
    output = []
    for row, vals, sample in zip(choices, features, samples, strict=True):
        if vals is None:
            output.append(None)
            continue
        if center is None:
            alpha = rhythm = 0.0
        elif sample is None:
            alpha = rhythm = 0.25
        else:
            alpha = np.abs(sample[0] - center[0]).mean()
            diff = np.abs(sample[1] - center[1])
            rhythm = 0.5 * diff.mean() + 0.5 * diff[:, 2].mean()
        output.append(np.array([1 - row["score"], *vals, alpha, rhythm]))
    return output


def rerank(lines, choices, *, apply):
    if not choices or not all(
        line.style.valid and len(line.unique) >= 3 for line in lines
    ):
        return
    # Restrict learned preferences to ordinary mixed/lowercase lettering.
    if (
        sum(c.islower() for line in lines for c in line.text) < 2
        or choices[0]["score"] < 0.72
    ):
        return
    if any(line.style.texture > 0.38 or line.style.irregular > 0.75 for line in lines):
        return
    # Keep very strong same-drawing hits ahead of mere neighbourhood agreement.
    if all(
        p["ink"] >= 0.95
        and p["error"] is not None
        and p["error"] <= max(1.25, line.height * 0.012)
        for line, p in zip(lines, choices[0]["per"], strict=True)
    ):
        return
    if apply:
        model = json.loads(MODEL.read_text())
        weights = np.array([model["weights"][k] for k in METRICS])
    values = measurements(references(lines), choices)
    for row, v in zip(choices, values, strict=True):
        if v is None:
            if apply:
                row["score"] = min(row["score"], 0.70)
            continue
        row["text_evidence"] = {
            k: round(float(x), 5) for k, x in zip(METRICS, v, strict=True)
        }
        if apply:
            row["score"] = float(np.clip(1 - v @ weights, 0, 1))
    if apply:
        choices.sort(key=lambda r: -r["score"])
