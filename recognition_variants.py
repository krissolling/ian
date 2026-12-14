"""Local extension of the recognition index: variable cuts and changed glyphs only."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, suppress
import json
from pathlib import Path
import re
import sqlite3
import tempfile
import zipfile

import freetype
import numpy as np
import uharfbuzz as hb

import recognition_index as idx

VERSION = 1
TAGS = re.compile(r"ss(?:0[1-9]|1[0-9]|20)|cv[0-9]{2}|salt|zero|lnum|onum")
SUB = np.dtype([("owner", "i4"), ("letter", "u1"), ("glyph", idx.DT)])
TEXT = " ".join(idx.CHARS)


def instances(axes):
    """A bounded grid, including the heavy end across width/optical size settings."""
    spec = {a["tag"]: a for a in axes if a["max"] > a["min"]}
    seen = set()

    def add(values):
        coords = tuple(
            sorted((k, v) for k, v in values.items() if v != spec[k]["default"])
        )
        if coords and coords not in seen:
            seen.add(coords)
            return dict(coords)

    w = spec.get("wght")
    if w:
        for t in (1, 0, 0.5, 0.75, 0.25, 0.875):
            yield add({"wght": w["min"] + (w["max"] - w["min"]) * t})
        for v in (400, 700):
            if w["min"] <= v <= w["max"]:
                yield add({"wght": v})
    for tag in ("wdth", "opsz", "ROND", "GRAD", "slnt", "ital", "XTRA", "SRIF", "MONO"):
        if tag not in spec:
            continue
        a = spec[tag]
        for x in (a["min"], a["max"]):
            yield add({tag: x})
            if w and tag in ("wdth", "opsz", "ROND", "SRIF"):
                yield add({tag: x, "wght": w["max"]})


def apply(ft, axes, spec):
    # caps["axes"] is in fvar order. Avoid loading all localized instance names.
    if axes:
        if not axes.keys() <= {a["tag"] for a in spec}:
            raise ValueError("Font axes changed since indexing")
        ft.set_var_design_coords([axes.get(a["tag"], a["default"]) for a in spec])


def _shape(font, features):
    b = hb.Buffer()
    b.add_str(TEXT)
    b.guess_segment_properties()
    hb.shape(font, b, features)
    return (
        [g.codepoint for g in b.glyph_infos][::2]
        if len(b.glyph_infos) == len(TEXT)
        else []
    )


def _batch(jobs):
    meta, blocks, changes = [], [], []
    failed = 0
    for j, path, number, axes, tags in jobs:
        try:
            ft = freetype.Face(path, index=number)
            ft.set_pixel_sizes(0, 96)
            if tags:
                font = hb.Font(hb.Face(hb.Blob.from_file_path(path), number))
                base = _shape(font, {})
                for tag in tags:
                    ids = _shape(font, {tag: True})
                    if not ids or not base or ids == base:
                        continue
                    diff = []
                    for i, (a, b) in enumerate(zip(base, ids)):
                        if a == b or not b:
                            continue
                        rec = idx.record(ft, b)
                        if rec is not None:
                            diff.append((len(meta), i, rec))
                    if diff:
                        changes.extend(diff)
                        meta.append((j, {}, tag, -1))
            for setting in instances(axes):
                if not setting:
                    continue
                apply(ft, setting, axes)
                block = np.zeros(len(idx.CHARS), dtype=idx.DT)
                for i, c in enumerate(idx.CHARS):
                    gid = ft.get_char_index(ord(c))
                    if gid:
                        rec = idx.record(ft, gid)
                        if rec is not None:
                            block[i] = rec
                meta.append((j, setting, "", len(blocks)))
                blocks.append(block)
        except (
            freetype.FT_Exception,
            OSError,
            ValueError,
            RuntimeError,
            hb.HarfBuzzError,
        ):
            failed += 1
    return meta, blocks, np.array(changes, dtype=SUB), failed


def build(db_path, workers=8, force=False):
    root = idx.index_path(db_path)
    path = root.with_name(f"recipes-{VERSION}-{root.stem[8:]}.npz")
    if path.is_file() and not force:
        return path
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    jobs = []
    with closing(
        sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        rows = db.execute("select path,face_index,caps from fonts order by id")
        for j, (p, i, raw) in enumerate(rows):
            caps = json.loads(raw or "{}")
            tags = sorted(t for t in caps.get("gsub", []) if TAGS.fullmatch(t))
            if tags or caps.get("axes"):
                jobs.append((j, p, i, caps.get("axes", []), tags))
    meta, blocks, diffs = [], [], []
    failed = 0
    if jobs:
        with ProcessPoolExecutor(
            max_workers=min(workers, (len(jobs) + 47) // 48)
        ) as pool:
            for batch, arr, delta, errors in pool.map(
                _batch, (jobs[n : n + 48] for n in range(0, len(jobs), 48))
            ):
                delta["owner"] += len(meta)
                diffs.append(delta)
                meta.extend(
                    (j, axes, tag, k + len(blocks) if k >= 0 else -1)
                    for j, axes, tag, k in batch
                )
                blocks.extend(arr)
                failed += errors
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            np.savez(
                f,
                metadata=json.dumps(meta),
                failed=failed,
                samples=np.stack(blocks, axis=1)
                if blocks
                else np.zeros((len(idx.CHARS), 0), idx.DT),
                changes=np.concatenate(diffs) if diffs else np.zeros(0, SUB),
            )
        if idx.index_path(db_path) != root:
            raise RuntimeError("Library changed while measuring variations")
        tmp.replace(path)
        for prev in path.parent.glob("recipes-*.npz"):
            if (
                prev != path
                and re.fullmatch(r"recipes-\d+-[0-9a-f]{24}\.npz", prev.name)
                and idx.index_path(db_path) == root
            ):
                with suppress(OSError):
                    prev.unlink()
    finally:
        tmp.unlink(missing_ok=True)
    return path


class Variants:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as blob:
            self.meta = json.loads(str(blob["metadata"]))
            self.failed = int(blob["failed"])
            self.samples = blob["samples"]
            changes = blob["changes"]
        self.parent = np.asarray([r[0] for r in self.meta], int)
        self.variable = np.flatnonzero([r[3] >= 0 for r in self.meta])
        self.changes = {
            c: changes[changes["letter"] == i] for i, c in enumerate(idx.CHARS)
        }


def load(db_path):
    try:
        return Variants(build(db_path))
    except (KeyError, ValueError, EOFError, zipfile.BadZipFile):
        return Variants(build(db_path, force=True))


if __name__ == "__main__":
    import sys

    p = build(Path(sys.argv[1]))
    v = Variants(p)
    print(p, len(v.meta), len(v.variable), sum(map(len, v.changes.values())), v.failed)
