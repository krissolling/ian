"""Content-addressed source inventory and character postings, separate from visual measurements."""

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import zlib

import numpy as np
from fontTools.ttLib import TTFont, TTCollection
import uharfbuzz as hb

import fontsim as F

VERSION = 1
FORMATS = F.FONT_EXTS | {".woff", ".woff2"}
LEGACY = {
    ".pfb",
    ".pfa",
    ".eot",
    ".dfont",
    ".suit",
    ".fon",
    ".fnt",
    ".otb",
    ".bdf",
    ".pcf",
}


def path_for(db):
    return Path(db).with_suffix(".catalogue.db")


def stamp(path):
    st = path.stat()
    return st.st_size, st.st_mtime_ns, st.st_ctime_ns


def standard_bytes(data):
    """HarfBuzz accepts sfnt, not compressed WOFF containers. Never modify the source."""
    if data[:4] not in (b"wOFF", b"wOF2"):
        return data
    with TTFont(BytesIO(data), recalcTimestamp=False) as tt:
        tt.flavor = None
        out = BytesIO()
        tt.save(out)
        return out.getvalue()


def inspect_face(tt, index, data):
    family, name, style = F.name_of(tt)
    n = tt["name"]
    w = getattr(tt.get("OS/2"), "usWeightClass", 400)
    italic = bool(getattr(tt.get("post"), "italicAngle", 0)) or any(
        k in style.lower() for k in ("italic", "slant", "oblique")
    )
    axes = (
        [
            dict(tag=a.axisTag, min=a.minValue, max=a.maxValue, default=a.defaultValue)
            for a in tt["fvar"].axes
        ]
        if "fvar" in tt
        else []
    )
    tags = set()
    for table in ("GSUB", "GPOS"):
        if table in tt:
            try:
                tags.update(
                    t.FeatureTag for t in tt[table].table.FeatureList.FeatureRecord
                )
            except (AttributeError, KeyError):
                pass
    if tt.flavor:
        chars = sorted(tt.getBestCmap() or {})
    else:
        chars = list(hb.Face(data, index).unicodes)
    values = np.asarray(chars, dtype="<u4").tobytes()
    return (
        index,
        name,
        family,
        style,
        w,
        int(italic),
        n.getDebugName(6),
        n.getDebugName(5),
        json.dumps(axes),
        json.dumps(sorted(tags)),
        len(chars),
        zlib.compress(values, 1),
    )


def scan(filename):
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    path = Path(filename)
    before = (None, None, None)
    digest = None
    faces = []
    issues = []
    try:
        before = stamp(path)
        data = path.read_bytes()
        if stamp(path) != before:
            raise OSError("File changed during scan")
        digest = sha256(data).hexdigest()
        if path.suffix.lower() in LEGACY:
            return filename, before, digest, [], "unsupported", path.suffix.lower()
        stream = BytesIO(data)
        fonts = (
            TTCollection(stream, lazy=True).fonts
            if data[:4] == b"ttcf"
            else [TTFont(stream, lazy=True)]
        )
        for index, tt in enumerate(fonts):
            try:
                faces.append(inspect_face(tt, index, data))
            except Exception as exc:
                issues.append(f"{index}: {type(exc).__name__} {exc}"[:240])
    except Exception as exc:
        issues.append(f"{type(exc).__name__} {exc}"[:240])
    status = (
        "partial" if issues and faces else "failed" if issues or not faces else "ok"
    )
    return filename, before, digest, faces, status, " | ".join(issues) or None


def init(db):
    db.executescript("""
    create table if not exists sources(path text primary key,size integer,mtime integer,ctime integer,sha text,status text,problem text);
    create index if not exists by_sha on sources(sha);
    create table if not exists faces(uid text primary key,sha text,num integer,name text,family text,style text,weight integer,italic integer,ps text,version text,axes text,tags text,points integer,charset integer);
    create index if not exists face_sha on faces(sha);
    create index if not exists face_name on faces(name collate nocase);
    create index if not exists ps_name on faces(ps collate nocase);
    create index if not exists family_name on faces(family collate nocase);
    create table if not exists charsets(id integer primary key,chars blob unique);
    create table if not exists measured(fid integer primary key,uid text);
    create index if not exists by_uid on measured(uid);
    create table if not exists metadata(k text primary key,v text);
    create table if not exists postings(cp integer primary key,bits blob);
    """)


def postings(db):
    # Most families share a cmap. Store one bit per distinct character set.
    db.execute("delete from charsets where id not in (select charset from faces)")
    size = db.execute("select coalesce(max(id),0)+1 from charsets").fetchone()[0]
    entries = collections.defaultdict(list)
    for i, blob in db.execute("select id,chars from charsets"):
        for cp in np.frombuffer(zlib.decompress(blob), dtype="<u4").tolist():
            entries[cp].append(i)

    def encode():
        bits = np.zeros(size, dtype=np.uint8)
        for cp, ids in entries.items():
            bits.fill(0)
            bits[ids] = 1
            yield cp, zlib.compress(np.packbits(bits).tobytes(), 1)

    db.execute("delete from postings")
    db.executemany("insert into postings values(?,?)", encode())


def discover(roots):
    paths = set()

    def error(exc):
        raise exc

    for root in roots:
        root = Path(root).expanduser().absolute()
        if not root.is_dir():
            raise LookupError(f"Missing source directory: {root}")
        for folder, _, files in os.walk(root, onerror=error):
            for name in files:
                if name.startswith("._"):
                    continue
                if Path(name).suffix.lower() in FORMATS | LEGACY:
                    paths.add(str(Path(folder) / name))
    return paths


def saved_roots(database):
    path = path_for(Path(database).resolve())
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("select v from metadata where k='roots'").fetchone()
    return json.loads(row[0]) if row else []


def build(database, roots, workers=8):
    database = Path(database).resolve(strict=True)
    target = path_for(database)
    if target == database:
        raise ValueError("Use the measured database as --db")
    roots = [str(Path(p).expanduser().absolute()) for p in roots] or saved_roots(
        database
    )
    if not roots:
        raise LookupError("Specify at least one font directory for the first build.")
    generation = F.database_generation(database)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as visual:
        measured = visual.execute(
            "select id,path,face_index,full_name from fonts"
        ).fetchall()
    paths = discover(roots) | {str(Path(p).absolute()) for _, p, _, _ in measured}
    with tempfile.NamedTemporaryFile(
        dir=target.parent, suffix=".db", delete=False
    ) as t:
        tmp = Path(t.name)
    try:
        with closing(sqlite3.connect(tmp)) as db:
            if target.exists():
                with closing(
                    sqlite3.connect(target.as_uri() + "?mode=ro", uri=True)
                ) as old:
                    if old.execute("pragma user_version").fetchone()[0] != VERSION:
                        raise LookupError(
                            "Unexpected catalogue version. Move the old catalogue aside first."
                        )
                    old.backup(db)
            init(db)
            previous = {
                p: (a, b, c, s)
                for p, a, b, c, s in db.execute(
                    "select path,size,mtime,ctime,status from sources"
                )
            }
            db.executemany(
                "delete from sources where path=?",
                ((p,) for p in previous.keys() - paths),
            )
            jobs = []
            for p in sorted(paths):
                if p in previous and previous[p][3] in ("ok", "unsupported"):
                    try:
                        if stamp(Path(p)) == previous[p][:3]:
                            continue
                    except OSError:
                        pass
                jobs.append(p)
            print(
                f"{len(paths)} source paths, {len(jobs)} to inspect",
                file=sys.stderr,
                flush=True,
            )
            char_ids = {
                blob: i for i, blob in db.execute("select id,chars from charsets")
            }
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for i, (p, st, digest, faces, status, issue) in enumerate(
                    pool.map(scan, jobs, chunksize=32), 1
                ):
                    db.execute(
                        "insert or replace into sources values(?,?,?,?,?,?,?)",
                        (p, *st, digest, status, issue),
                    )
                    for row in faces:
                        raw = row[-1]
                        if raw not in char_ids:
                            char_ids[raw] = db.execute(
                                "insert into charsets(chars) values(?)", (raw,)
                            ).lastrowid
                        db.execute(
                            "insert or ignore into faces values(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (f"{digest}:{row[0]}", digest, *row[:-1], char_ids[raw]),
                        )
                    if i % 10000 == 0:
                        print(i, flush=True, file=sys.stderr)
                        db.commit()
            db.execute(
                "delete from faces where not exists(select 1 from sources s where s.sha=faces.sha and s.status in ('ok','partial'))"
            )
            old_links = dict(db.execute("select fid,uid from measured"))
            db.execute("delete from measured")
            # A replaced file is not evidence for a previously measured outline.
            for fid, path, index, name in measured:
                row = db.execute(
                    "select uid from faces join sources using(sha) where path=? and num=? and name=?",
                    (str(Path(path).absolute()), index, name),
                ).fetchone()
                trusted = row and (fid not in old_links or old_links.get(fid) == row[0])
                db.execute(
                    "insert into measured values(?,?)",
                    (fid, row[0] if trusted else None),
                )
            if jobs or previous.keys() != paths:
                postings(db)
            db.executemany(
                "insert or replace into metadata values(?,?)",
                [
                    ("generation", repr(generation)),
                    ("roots", json.dumps(list(map(str, roots)))),
                ],
            )
            db.execute(f"pragma user_version={VERSION}")
            db.commit()
            counts = dict(
                db.execute("select status,count(*) from sources group by status")
            )
            counts.update(
                faces=db.execute("select count(*) from faces").fetchone()[0],
                linked=db.execute("select count(uid) from measured").fetchone()[0],
                cmaps=db.execute("select count(*) from charsets").fetchone()[0],
                scanned=len(jobs),
            )
            if db.execute("pragma quick_check").fetchone() != ("ok",):
                raise RuntimeError("Invalid catalogue")
        if F.database_generation(database) != generation:
            raise RuntimeError("Visual library changed during catalogue build")
        tmp.replace(target)
        return counts
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=F.DB_PATH)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "roots",
        nargs="*",
        help="Complete set of source folders. Omit to refresh the saved roots.",
    )
    args = parser.parse_args()
    print(json.dumps(build(args.db, args.roots, args.workers), indent=2))
