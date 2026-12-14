"""Measure stroke texture, internal structure and irregularity on raster ink coverage."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, suppress

from pathlib import Path
import sqlite3
import sys
import tempfile

import cv2 as cv
import freetype
import numpy as np
import recognition_index as idx

VERSION = 1
# Neutral glyphs across stroke and counter types. Default instance, for recall only.
PROBES = "HEORSanogr"
FIELDS = (
    "jagged",
    "specks",
    "voids",
    "edge",
    "fine",
    "fragments",
    "counters",
    "enclosed",
    "channels",
    "stroke",
    "spread",
    "axis",
    "lean",
    "density",
    "tilt",
    "uneven",
)
KERNEL = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
SMALL = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))


def measure(ink):
    """Ink is a tightly cropped uint8 mask. Preserve aspect and pad the exterior."""
    h, w = ink.shape
    scale = 84 / max(h, w)
    gray = cv.resize(
        ink,
        (max(2, round(w * scale)), max(2, round(h * scale))),
        interpolation=cv.INTER_AREA if scale <= 1 else cv.INTER_LINEAR,
    )
    gray = cv.copyMakeBorder(gray, 4, 4, 4, 4, cv.BORDER_CONSTANT, value=0)
    mask = cv.threshold(gray, 105, 255, cv.THRESH_BINARY)[1]
    area = cv.countNonZero(mask)
    if area < 4:
        return np.full(len(FIELDS), np.nan, np.float32)
    comps = cv.connectedComponentsWithStats(mask, connectivity=8)[2][1:, 4]
    inv = cv.connectedComponentsWithStats(255 - mask, connectivity=4)[2][2:, 4]
    # Separate genuine counters and islands from tiny flecks of ink or exposed paper.
    tiny = max(7, area * 0.006)
    specks = np.log1p((comps < tiny).sum())
    holes = np.log1p((inv < tiny).sum())
    islands = np.log(max(1, int((comps >= tiny).sum())))
    count = np.log1p((inv >= tiny).sum())
    enclosed = inv[inv >= tiny].sum() / area
    closed = cv.morphologyEx(mask, cv.MORPH_CLOSE, KERNEL)
    opened = cv.morphologyEx(mask, cv.MORPH_OPEN, SMALL)
    fine = (cv.countNonZero(closed) - cv.countNonZero(opened)) / area
    # Fine boundary length in excess of a smoothed core distinguishes erosion from weight.
    contours = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    length = sum(cv.arcLength(c, True) for c in contours)
    approx = sum(cv.arcLength(cv.approxPolyDP(c, 1.25, True), True) for c in contours)
    jagged = max(0, length - approx) / max(1, length)
    edge = length / (2 * (gray.shape[0] + gray.shape[1] - 16))
    filled = cv.connectedComponentsWithStats(255 - closed, connectivity=4)[2][2:, 4]
    channels = np.clip((filled.sum() - inv.sum()) / area, 0, 1)
    # Local stroke diameters and their variability at distance-map ridges.
    dist = cv.distanceTransform(mask, cv.DIST_L2, 3)
    radii = dist[(dist >= cv.dilate(dist, SMALL)) & (dist > 0)]
    thick = radii.mean()
    spread = radii.std() / max(1, thick)
    smooth = cv.GaussianBlur(gray, (5, 5), 1)
    dx = cv.Sobel(smooth, cv.CV_32F, 1, 0)
    dy = cv.Sobel(smooth, cv.CV_32F, 0, 1)
    gx = np.abs(dx)
    gy = np.abs(dy)
    axis = np.minimum(gx, gy).sum() / max(1, (gx + gy).sum())
    lean = (dx * dy).sum() / max(1, (dx * dx + dy * dy).sum())
    # Estimate slope of cap/base edges from the top and bottom ink envelopes.
    width = gray.shape[1] - 8
    low = np.argmax(mask, axis=0)
    high = np.argmax(mask[::-1], axis=0)
    valid = low > 0
    xx = np.flatnonzero(valid) / max(width, 1)
    xx -= xx.mean()
    ends = np.stack([low[valid], high[valid]]).astype(float) / 84
    ends -= ends.mean(axis=1, keepdims=True)
    slope = (ends @ xx) / max(0.1, xx @ xx)
    tilt = float((slope[0] - slope[1]) / 2)
    uneven = np.abs(ends - slope[:, None] * xx).mean()
    return np.array(
        [
            jagged,
            specks,
            holes,
            edge,
            fine,
            islands,
            count,
            enclosed,
            channels,
            thick / 42,
            spread,
            axis,
            lean,
            area / ((gray.shape[0] - 8) * width),
            tilt,
            uneven,
        ],
        dtype=np.float32,
    )


def _batch(rows):
    cv.setNumThreads(1)
    block = np.full((len(rows), len(PROBES), len(FIELDS)), np.nan, np.float32)
    for i, (path, number) in enumerate(rows):
        try:
            ft = freetype.Face(path, index=number)
            ft.set_pixel_sizes(0, 176)
            for k, c in enumerate(PROBES):
                m = idx.bitmap(ft, c)
                if m is not None:
                    block[i, k] = measure(m)
        except (freetype.FT_Exception, OSError, ValueError, cv.error):
            continue
    return block


def build(db_path, workers=8, force=False):
    root = idx.index_path(db_path)
    path = root.with_name(f"surface-{VERSION}-{root.stem[8:]}.npy")
    if path.exists() and not force:
        return path
    path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    with closing(
        sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        rows = db.execute("select path,face_index from fonts order by id").fetchall()
    if not rows:
        raise ValueError("No library")
    with ProcessPoolExecutor(max_workers=min(workers, (len(rows) + 63) // 64)) as pool:
        chunks = []
        for j, part in enumerate(
            pool.map(_batch, (rows[i : i + 64] for i in range(0, len(rows), 64)))
        ):
            chunks.append(part)
            if j % 100 == 0:
                print(j * 64, len(rows), file=sys.stderr, flush=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            np.save(f, np.concatenate(chunks), allow_pickle=False)
        if idx.index_path(db_path) != root:
            raise RuntimeError("Library changed during build")
        tmp.replace(path)
        for prev in path.parent.glob(
            "surface-" + str(VERSION) + "-" + "[a-f0-9]" * 24 + ".npy"
        ):
            if prev != path and idx.index_path(db_path) == root:
                with suppress(OSError):
                    prev.unlink()
    finally:
        tmp.unlink(missing_ok=True)
    return path


# Ranges express a meaningful difference on the normalized grid. A weak or
# absent trait should never reward a missing drawing.
SCALES = np.array(
    [
        0.042,
        0.9,
        0.9,
        1.0,
        0.16,
        0.68,
        0.7,
        0.45,
        0.12,
        0.12,
        0.40,
        0.12,
        0.18,
        0.36,
        0.42,
        0.16,
    ]
)
TEXTURE = [0, 1, 2, 3, 4]
STRUCTURE = [5, 6, 7, 8]
STROKE = [9, 10, 11, 12, 13, 14, 15]


def load(path, faces):
    """Resolve rows by face ID, including when a test library has been restricted."""
    with closing(
        sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        pos = {
            fid: i
            for i, (fid,) in enumerate(db.execute("select id from fonts order by id"))
        }
    source = build(path)
    try:
        data = np.load(source, allow_pickle=False, mmap_mode="r")
        if data.shape != (len(pos), len(PROBES), len(FIELDS)):
            raise ValueError("stale shape")
    except (ValueError, EOFError):
        data = np.load(build(path, force=True), allow_pickle=False, mmap_mode="r")
    data = data[[pos[f["id"]] for f in faces]]
    valid = np.isfinite(data[:, :, 0])
    count = valid.sum(axis=1)
    result = np.nansum(data, axis=1) / np.maximum(count[:, None], 1)
    result[count < 4] = np.nan
    return result


def strength(v):
    """Detect repeated surface detail while discounting simple thin outlines."""
    return np.clip(
        np.maximum.reduce(
            (
                (v[..., 0] - 0.050) / 0.040,
                (v[..., 1] + v[..., 2] - 0.24) / 1.9,
                (v[..., 3] - 1.92) / 1.45,
                (v[..., 5] - 0.16) / 0.76,
                (v[..., 4] - 0.07) / 0.37,
            )
        ),
        0,
        1,
    )


def axis_motion(boxes, text):
    """Measure vertical movement after grouping comparable letter heights."""
    boxes = boxes.reshape(-1, 4)
    chars = [c for c in text if c != " "]
    if len(chars) != len(boxes):
        return np.zeros(3)
    heights = boxes[:, 3] - boxes[:, 1]
    scale = max(1.0, float(max(heights)))

    def spread(coord, groups):
        parts = []
        for group in groups:
            v = [x for c, x in zip(chars, coord) if c in group]
            if len(v) > 1:
                parts.extend(np.abs(v - np.median(v)))
        return np.mean(parts) / scale if parts else 0.0

    caps = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    return np.array(
        [
            spread(boxes[:, 3], [caps + "abcdefhiklmnorstuvwxz"]),
            spread(boxes[:, 1], [caps, "acegmnopqrsuvwxyz", "bdfhiklt"]),
            np.std(heights) / scale,
        ]
    )


def mean_distance(arr):
    # Limit the influence of any one extreme aspect of a decorative face.
    return np.minimum(np.abs(arr) / SCALES, 1.5)


class Style:
    def __init__(self, letters, text, boxes):
        self.chars = [g.char for g in letters]
        a = np.array([measure(g.ink) for g in letters])
        self.valid = bool(
            np.isfinite(a).all() and max(g.ink.shape[0] for g in letters) >= 32
        )
        self.a = np.nan_to_num(a)
        self.mean = self.a.mean(0)
        self.motion = axis_motion(boxes, text)
        self.texture = float(strength(self.mean)) if self.valid else 0.0
        # High variation in tilt, stroke and baseline is useful for hand-drawn designs.
        self.spread = self.a[:, [9, 12, 13, 14]].std(0)
        self.irregular = (
            float(
                np.clip(
                    max(
                        (max(self.motion[:2]) - 0.025) / 0.065,
                        (self.spread[0] - 0.045) / 0.07,
                        (self.spread[1] - 0.105) / 0.085,
                        (self.spread[3] - 0.24) / 0.24,
                    ),
                    0,
                    1,
                )
            )
            if self.valid
            else 0.0
        )

    def evidence(self):
        return dict(
            texture=round(self.texture, 3),
            irregularity=round(self.irregular, 3),
            baseline_spread=round(float(self.motion[0]), 4),
            stroke_spread=round(float(self.spread[0]), 4),
            fragments=round(float(np.expm1(self.mean[5])), 2),
            fine_detail=round(float(self.mean[4]), 3),
            boundary_excess=round(float(self.mean[0]), 4),
            small_voids=round(float(np.expm1(self.mean[2])), 2),
            counters=round(float(np.expm1(self.mean[6])), 2),
            narrow_channels=round(float(self.mean[8]), 4),
            tilt_spread=round(float(self.spread[3]), 4),
        )

    def recall(self, bank):
        """Extra proposal lane. Texture can be close even when counters move."""
        d = mean_distance(bank - self.mean)
        cost = (
            0.40 * d[:, TEXTURE].mean(1)
            + 0.16 * d[:, [5, 8]].mean(1)
            + 0.20 * d[:, STROKE].mean(1)
            + 0.24 * np.abs(strength(bank) - self.texture)
        )
        return np.nan_to_num(cost, nan=3.0)

    def compare(self, bitmaps, boxes, text):
        other = np.array([measure(bitmaps[c]) for c in self.chars])
        if not self.valid or not np.isfinite(other).all():
            return None
        mean = other.mean(0)
        d = mean_distance(mean - self.mean)
        by_letter = mean_distance(other - self.a).mean(0)
        texture = 0.54 * d[TEXTURE].mean() + 0.46 * abs(strength(mean) - self.texture)
        structure = by_letter[STRUCTURE].mean()
        strokes = by_letter[STROKE].mean()
        variation = np.abs(other[:, [9, 12, 13, 14]].std(0) - self.spread)
        motion = np.abs(axis_motion(boxes, text) - self.motion)
        uneven = np.minimum(
            1.5,
            np.r_[variation / [0.05, 0.08, 0.11, 0.22], motion / [0.045, 0.06, 0.08]],
        ).mean()
        return np.array([texture, structure, strokes, uneven], float)

    def penalty(self, cost):
        texture, structure, stroke, irregularity = cost
        return (
            (0.046 + 0.28 * self.texture) * texture
            + (0.047 + 0.047 * self.texture) * structure
            + 0.082 * stroke
            + (0.036 + 0.17 * self.irregular) * irregularity
        )


def challenge(texts):
    """Independent candidate stress word. Do not invent a reference for it."""
    seen = set("".join(texts).lower())
    words = (
        "Quick",
        "Jazz",
        "Fjord",
        "Waltz",
        "Boxy",
        "Rhythm",
        "Puck",
        "Design",
        "Fresh",
        "Knit",
        "Jump",
        "Vivid",
        "Bold",
        "Fuzzy",
    )
    word = min(words, key=lambda w: len(set(w.lower()) & seen))
    if all(not c.islower() for t in texts for c in t):
        return word.upper()
    if all(not c.isupper() for t in texts for c in t):
        return word.lower()
    return word


def check_word(face, axes, features, word, lines):
    """Shape a new word and compare broad stroke and texture traits across letters."""
    from agent_tools import open_font, shape, Unverified

    font = open_font(face)
    if axes:
        font.set_variations(axes)
    ft = freetype.Face(face["path"], index=face["face_index"])
    ft.set_pixel_sizes(0, 160)
    if axes:
        from recognition_variants import apply

        apply(ft, axes, face["caps"]["axes"])
    run = shape(font, word, features)
    samples = []
    for g in run.glyph_infos:
        if word[g.cluster].isspace():
            continue
        m = idx.glyph_bitmap(ft, g.codepoint)
        if m is None:
            raise Unverified("blank glyph")
        samples.append(measure(m))
    if not samples or not np.isfinite(samples).all():
        raise Unverified("no measurable ink")
    candidate = np.mean(samples, axis=0)
    ref = np.mean([line.style.mean for line in lines], axis=0)
    drift = mean_distance(candidate - ref)
    texture = abs(strength(candidate) - strength(ref))
    cost = (
        0.48 * texture
        + 0.25 * drift[TEXTURE].mean()
        + 0.27 * drift[[9, 10, 11, 12, 13]].mean()
    )
    advance = sum(p.x_advance for p in run.glyph_positions) / font.face.upem
    return float(cost), round(advance, 5)


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
