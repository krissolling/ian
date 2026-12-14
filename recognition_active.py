"""Choose a follow-up from disagreements among the actual proposed font recipes."""

import string
from itertools import combinations, permutations

import cv2 as cv
import freetype
import numpy as np

from agent_tools import shape, Unverified
from recognition_index import glyph_bitmap
from recognition_text import cut, settings

ALPHABET = string.ascii_uppercase + string.ascii_lowercase


def validate_pool(available):
    if available is not None and (
        len(available) > 128
        or not available.strip()
        or not set(available) <= set(ALPHABET + " ")
    ):
        raise LookupError(
            "Use available_glyphs for the Latin letters available in the source, preserving case."
        )


def _drawings(row, letters):
    """Draw single letters without fallback. Return owned arrays before the next FT load."""
    font, ft = settings(row["face"], row["axes"], 160)
    drawings = {}
    for c in letters:
        try:
            run = shape(font, c, row["features"])
            if len(run.glyph_infos) != 1:
                continue
            m = glyph_bitmap(ft, run.glyph_infos[0].codepoint)
            if m is None:
                continue
            ink = cut(m)
            h, w = ink.shape
            mask = (
                cv.resize(ink, (36, 36), interpolation=cv.INTER_AREA).astype(np.float32)
                / 255
            )
            drawings[c] = (mask, np.log(w / h))
        except (Unverified, ValueError, RuntimeError, freetype.FT_Exception, cv.error):
            continue
    return drawings


def _distances(a, b):
    x, ratio = a
    y, other = b
    overlap = np.abs(x - y).sum() / max(1.0, x.sum() + y.sum())
    return 0.75 * overlap + 0.25 * min(0.5, abs(ratio - other))


def choose(chars, distance, scores, count=5):
    """Greedily separate likely pairs. Diminish the reward for separating the same pair twice."""
    weights = np.exp((np.asarray(scores) - max(scores)) / 0.035)
    pairs = list(combinations(weights, 2))
    mass = np.array([x * y for x, y in pairs])
    mass /= mass.sum()
    remaining = mass.copy()
    options = list(range(len(chars)))
    picks = []
    for step in range(count):
        if not options:
            break
        # A capital provides a common height reference for other letters.
        group = [i for i in options if chars[i].isupper() == (step == 0)]
        if step == 0 and group:
            # Avoid spending the only available lowercase slot on its uppercase partner.
            if sum(c.islower() for c in chars) < count:
                group = [i for i in group if chars[i].lower() not in chars] or group
        gain = 1 - np.exp(-distance / 0.15)
        best = max(group or options, key=lambda i: float(gain[i] @ remaining))
        if not np.any(distance[best] > 1e-6):
            break
        c = chars[best]
        picks.append(
            dict(letter=c, disagreement=round(float(distance[best] @ mass), 4))
        )
        remaining *= 1 - 0.72 * gain[best]
        options = [i for i in options if chars[i].lower() != c.lower()]
    return picks


def representative(chars, costs, drawings):
    """Reward letters whose pairwise differences recur elsewhere in these families."""
    shared = sorted(set.intersection(*(set(face) for face in drawings)))
    reference = np.array(
        [[_distances(a[c], b[c]) for a, b in combinations(drawings, 2)] for c in shared]
    )

    def unit(x):
        x = x - x.mean(axis=1, keepdims=True)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    similarity = unit(costs) @ unit(reference).T
    similarity *= np.array([[c.lower() != s.lower() for s in shared] for c in chars])
    repeated = np.maximum(similarity, 0).mean(1)
    # Prefer substantial ink over a sparse accent or a solitary narrow stroke.
    areas = np.array(
        [np.mean([f[c][0].mean() * np.exp(f[c][1]) for f in drawings]) for c in chars]
    )
    reliability = np.clip(areas / 0.16, 0.45, 1)
    priority = (0.2 + repeated) * reliability
    return np.minimum(costs, 0.16) * priority[:, None]


def separate(picks, rows):
    """Order the chosen lowercase letters to avoid colliding bounding boxes."""
    if len(picks) < 3:
        return picks
    gaps = np.full((len(picks), len(picks)), np.inf)
    for row in rows:
        try:
            font, _ = settings(row["face"], row["axes"], 160)
            for i, a in enumerate(picks):
                for j, b in enumerate(picks[1:], 1):
                    if i == j:
                        continue
                    buf = shape(font, a["letter"] + b["letter"], row["features"])
                    g = buf.glyph_infos
                    if len(g) != 2:
                        gaps[i, j] = -1
                        continue
                    x, y = (font.get_glyph_extents(v.codepoint) for v in g)
                    if x and y:
                        p, q = buf.glyph_positions
                        gap = (
                            p.x_advance
                            + q.x_offset
                            + y.x_bearing
                            - p.x_offset
                            - x.x_bearing
                            - x.width
                        ) / font.face.upem
                        gaps[i, j] = min(gaps[i, j], gap)
        except (OSError, RuntimeError, ValueError, Unverified, freetype.FT_Exception):
            continue

    def score(path):
        return sum(min(0.06, gaps[a, b]) for a, b in zip(path, path[1:]))

    paths = ((0, *p) for p in permutations(range(1, len(picks))))
    return [picks[i] for i in max(paths, key=score)]


def suggest(text, rows, available=None, strategy="contrast"):
    """Only the seen text, candidate files and allowed character set enter this policy."""
    validate_pool(available)
    allowed = set(ALPHABET if available is None else available)
    letters = [c for c in ALPHABET if c in allowed and c.lower() not in text.lower()]
    if len(rows) < 2 or not letters:
        return None
    drawings = []
    for row in rows[:8]:
        try:
            drawings.append(
                _drawings(row, ALPHABET if strategy == "representative" else letters)
            )
        except (Unverified, OSError, ValueError, RuntimeError, freetype.FT_Exception):
            return None
    chars = [c for c in letters if all(c in face for face in drawings)]
    if not chars:
        return None
    costs = np.array(
        [[_distances(a[c], b[c]) for a, b in combinations(drawings, 2)] for c in chars]
    )
    selection = (
        representative(chars, costs, drawings)
        if strategy == "representative"
        else costs
    )
    picks = choose(chars, selection, [round(r["score"], 4) for r in rows[:8]])
    if strategy == "representative":
        picks = separate(picks, rows[:8])
        for item in picks:
            item["disagreement"] = round(
                float(np.mean(costs[chars.index(item["letter"])])), 4
            )
    if not picks:
        return None
    return dict(
        strategy=strategy,
        text="".join(p["letter"] for p in picks),
        letters=picks,
        eligible="".join(chars),
        families=len(drawings),
        instruction="Experimental. Prefer a clear sample with new letters. Find these letters in another sample of the same face, or set this string. Supply the actual lettering and crop as second. Higher disagreement means the alternatives differ more.",
    )


def restore(rows, library):
    """Reconstitute a saved shortlist using its own settings, for replay only."""
    return [
        dict(
            face=library.by_name[r["name"]],
            axes=r.get("axes", {}),
            features=dict.fromkeys(r.get("features", []), True),
            score=r["similarity"],
        )
        for r in rows
    ]


def confidence(text, height, overlap, *, default=True):
    """Historical first-place success under a family holdout. No identity inference."""
    import math
    import json
    from pathlib import Path

    if not default or not (
        height >= 32 and 4 <= len(text) <= 6 and text.isalpha() and text.istitle()
    ):
        return {"status": "outside_calibration"}
    model = Path(__file__).with_name("recognition_confidence.json")
    if not model.is_file():
        return {"status": "not_calibrated"}
    calibration = json.loads(model.read_text())
    if not calibration["low"] <= overlap <= calibration["high"]:
        return {"status": "outside_calibration"}
    x = (overlap - calibration["mean"]) / calibration["sd"]

    def estimate(key):
        params = calibration[key]
        return round(1 / (1 + math.exp(-params["intercept"] - params["slope"] * x)), 3)

    return dict(
        status="historical",
        families=calibration["n"],
        close=estimate("first"),
        close_both=estimate("both"),
        warning="Poor calibration on fresh text. Do not use these estimates as a decision threshold.",
        scope="First visual result on ordinary text with source family absent. One previous agent review. No identity probability.",
    )
