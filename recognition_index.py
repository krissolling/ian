"""Build a local, disposable shape index for screenshot retrieval, independent of the SQL schema."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
import sqlite3
import sys
import string
import shutil
from contextlib import suppress
import tempfile
import time

import freetype
import numpy as np
from PIL import Image

CHARS = string.ascii_letters + string.digits
SIDE = 16
DT = np.dtype([("box", "<i2", 4), ("image", "u1", (SIDE, SIDE))])
VERSION = 1


def bitmap(face, char):
    gid = face.get_char_index(ord(char))
    return glyph_bitmap(face, gid)


def glyph_bitmap(face, gid):
    if not gid:
        return None
    face.load_glyph(
        gid,
        freetype.FT_LOAD_RENDER
        | freetype.FT_LOAD_NO_HINTING
        | freetype.FT_LOAD_NO_BITMAP,
    )
    b = face.glyph.bitmap
    if (
        b.pixel_mode != freetype.FT_PIXEL_MODE_GRAY
        or b.pitch <= 0
        or not b.rows
        or not b.width
        or max(b.width, b.rows) > 2048
    ):
        return None
    # This view is valid only until the face is asked to load another glyph.
    return np.ctypeslib.as_array(b._FT_Bitmap.buffer, shape=(b.rows, b.pitch))[
        :, : b.width
    ]


def record(ft, gid):
    m = glyph_bitmap(ft, gid)
    if m is None:
        return None
    box = Image.fromarray(m).getbbox()
    if not box:
        return None
    a, t, b, v = box
    img = Image.fromarray(m[t:v, a:b]).resize((SIDE, SIDE), Image.Resampling.BOX)
    dims = np.clip(
        (b - a, v - t, ft.glyph.bitmap_top - t, round(ft.glyph.advance.x / 64)),
        -32768,
        32767,
    )
    return dims, np.asarray(img)


def _batch(rows):
    block = np.zeros((len(CHARS), len(rows)), dtype=DT)
    for j, (path, index) in enumerate(rows):
        try:
            ft = freetype.Face(path, index=index)
            ft.set_pixel_sizes(0, 96)
        except (freetype.FT_Exception, OSError, ValueError):
            continue
        for i, c in enumerate(CHARS):
            try:
                rec = record(ft, ft.get_char_index(ord(c)))
                if rec is not None:
                    block[i, j] = rec
            except (ValueError, freetype.FT_Exception):
                continue
    return block


def index_path(db_path):
    from fontsim import database_generation

    path = Path(db_path).resolve()
    version = repr((VERSION, CHARS, DT.descr, str(path), database_generation(path)))
    root = Path(
        os.environ.get(
            "FONTSIM_SCREEN_CACHE",
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fontsim",
        )
    )
    namespace = hashlib.sha256(str(path).encode()).hexdigest()[:16]
    return (
        root.expanduser()
        / ("screens-" + namespace)
        / ("letters-" + hashlib.sha256(version.encode()).hexdigest()[:24] + ".npy")
    )


def load(path, count):
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.shape != (len(CHARS), count) or data.dtype != DT:
        raise ValueError("Invalid screenshot index")
    return data


def build(db_path, workers):
    path = index_path(db_path)
    with sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("select path, face_index from fonts order by id").fetchall()
    if not rows:
        raise ValueError("No indexed faces")
    if path.is_file():
        try:
            load(path, len(rows))
            return path
        except (OSError, ValueError, EOFError):
            pass  # Rebuild an unreadable cache without touching the database.
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (
        shutil.disk_usage(path.parent).free
        < DT.itemsize * len(CHARS) * len(rows) + 16_777_216
    ):
        raise OSError("Insufficient free space for the screenshot cache")
    start = time.monotonic()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        arr = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=DT, shape=(len(CHARS), len(rows))
        )
        with ProcessPoolExecutor(
            max_workers=min(workers, (len(rows) + 95) // 96)
        ) as pool:
            batches = (rows[i : i + 96] for i in range(0, len(rows), 96))
            for n, block in enumerate(pool.map(_batch, batches)):
                arr[:, n * 96 : n * 96 + block.shape[1]] = block
                if n % 50 == 0:
                    print(
                        n * 96 + block.shape[1],
                        len(rows),
                        round(time.monotonic() - start, 1),
                        file=sys.stderr,
                        flush=True,
                    )
        print(
            "readable",
            int((arr["box"][:, :, 0].max(axis=0) > 0).sum()),
            file=sys.stderr,
            flush=True,
        )
        arr.flush()
        del arr
        if index_path(db_path) != path:
            raise RuntimeError("Library changed during build")
        tmp.replace(path)
        # This directory is private to a single database. Bound disk use across re-indexes.
        for previous in path.parent.glob("letters-" + "[0-9a-f]" * 24 + ".npy"):
            if previous != path and index_path(db_path) == path:
                with suppress(OSError):
                    previous.unlink()
    finally:
        tmp.unlink(missing_ok=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.environ.get("FONTSIM_DB", ".ian/library.db"))
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    args = parser.parse_args()
    print(build(args.db, args.workers))
