"""Read-only access to an atomically published source catalogue and its cmap masks."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import unicodedata as ud
import zlib

import numpy as np
import fontsim as F
from font_catalogue import VERSION, path_for, standard_bytes, stamp


def generation():
    return F.database_generation(path_for(F.DB_PATH))


def get(lib):
    current = generation()
    if getattr(lib, "catalogue_generation", None) != current:
        if getattr(lib, "catalogue", None):
            lib.catalogue.db.close()
        lib.catalogue = None
        if current[0] is not None:
            db = sqlite3.connect(
                path_for(F.DB_PATH).resolve().as_uri() + "?mode=ro", uri=True
            )
            db.row_factory = sqlite3.Row
            try:
                version = db.execute("pragma user_version").fetchone()[0]
                if version != VERSION:
                    raise LookupError("Rebuild the source catalogue for this version.")
                lib.catalogue = Catalogue(db, lib)
            except Exception:
                db.close()
                raise
        lib.catalogue_generation = current
    return lib.catalogue


def _required(text):
    # For each NFC code point accept a direct mapping, or a composed prefix
    # plus the remaining decomposed characters. This includes Hangul LV + T.
    # Ignore format controls and variation selectors here, leaving shaping final.
    for line in text:
        for c in ud.normalize("NFC",line):
            if ud.category(c) in ("Cf","Cc") or 0xfe00<=ord(c)<=0xfe0f or 0xe0100<=ord(c)<=0xe01ef:
                continue
            parts=ud.normalize("NFD",c)
            forms={tuple(map(ord,ud.normalize("NFC",parts[:i])+parts[i:])) for i in range(len(parts)+1)}
            yield tuple(sorted(forms))


class Catalogue:
    def __init__(self, db, lib):
        self.db = db
        self.current = db.execute(
            "select v from metadata where k='generation'"
        ).fetchone()[0] == repr(lib.generation)
        self.ids = {}
        self.codes = np.zeros(len(lib.fonts), dtype=np.int32)
        self.valid = np.ones(len(lib.fonts), dtype=bool)
        if self.current:
            for fid, uid, charset in db.execute(
                "select fid,uid,charset from measured left join faces using(uid)"
            ):
                if fid not in lib.pos:
                    continue
                i = lib.pos[fid]
                self.valid[i] = uid is not None
                if uid is not None:
                    self.ids[fid] = uid
                    self.codes[i] = charset
        self.size = db.execute("select coalesce(max(id),0)+1 from charsets").fetchone()[
            0
        ]
        self.posting = lru_cache(maxsize=512)(self._posting)

    def _posting(self, cp):
        bit = self.db.execute("select bits from postings where cp=?", (cp,)).fetchone()
        if not bit:
            return np.zeros(self.size, dtype=bool)
        return np.unpackbits(
            np.frombuffer(zlib.decompress(bit[0]), np.uint8), count=self.size
        ).view(bool)

    def allowed(self, lines):
        chars = set(_required(lines))
        masks = np.ones(self.size, dtype=bool)
        for forms in chars:
            if len(forms)==1 and len(forms[0])==1:
                masks &= self.posting(forms[0][0])
                continue
            allowed=np.zeros(self.size,dtype=bool)
            for form in forms:
                allowed |= np.logical_and.reduce([self.posting(cp) for cp in form])
            masks &= allowed
        return masks

    def mask(self, lines):
        if not self.current:
            return None
        if not lines:
            return self.valid
        masks = self.allowed(lines)
        masks[0] = True
        return masks[self.codes] & self.valid

    def face(self, uid):
        row = self.db.execute("select * from faces where uid=?", (uid,)).fetchone()
        if not row:
            raise LookupError(
                "Unknown source ID. Use catalogue_fonts to refresh the selection."
            )
        for r in self.db.execute(
            "select path,size,mtime,ctime from sources where sha=? and status in ('ok','partial') order by path",
            (row["sha"],),
        ):
            path = Path(r[0])
            try:
                if stamp(path) != tuple(r)[1:]:
                    continue
            except OSError:
                continue
            return dict(
                name=row["name"],
                family=row["family"],
                style=row["style"],
                path=str(path),
                face_index=row["num"],
                uid=uid,
                caps=dict(
                    axes=json.loads(row["axes"]), gsub=json.loads(row["tags"]), gpos=[]
                ),
                weight_class=row["weight"],
                italic=bool(row["italic"]),
            )
        raise LookupError(
            "All copies changed or disappeared. Refresh the source catalogue."
        )

    def rows(self, query, variable, include_trials, axes, tags, lines):
        terms = []
        params = []
        if query:
            terms.append(
                "(name=? collate nocase or family=? collate nocase or ps=? collate nocase or uid=?)"
            )
            params.extend([query] * 4)
        if variable is not None:
            terms.append("axes!='[]'" if variable else "axes='[]'")
        where = " where " + " and ".join(terms) if terms else ""
        bits = self.allowed(lines)
        for r in self.db.execute(
            "select * from faces"
            + where
            + (
                " order by italic,abs(weight-400),points desc,uid"
                if query
                else " order by name collate nocase,uid"
            ),
            params,
        ):
            if not bits[r["charset"]]:
                continue
            if not include_trials and F.TRIAL.search(r["name"] + " " + r["family"]):
                continue
            if axes and not set(axes) <= {a["tag"] for a in json.loads(r["axes"])}:
                continue
            if tags and not set(tags) <= set(json.loads(r["tags"])):
                continue
            yield r


def read_source(face):
    data = Path(face["path"]).read_bytes()
    if (
        face.get("uid")
        and sha256(data).hexdigest() + ":" + str(face["face_index"]) != face["uid"]
    ):
        raise LookupError(
            "Source file changed. Refresh the catalogue and reselect this font."
        )
    try:
        return standard_bytes(data)
    except Exception as exc:
        raise LookupError(
            "Cannot decode this web font. Select a different source_id."
        ) from exc


def catalogue_fonts(
    query: str | None = None,
    lines: list[str] | None = None,
    variable: bool | None = None,
    axes: list[str] | None = None,
    opentype_features: list[str] | None = None,
    include_trials: bool = False,
    k: int = 5,
    offset: int = 0,
) -> dict:
    """Inspect all source versions by exact face, family, PostScript name or source_id.
    Also find non-Latin and unmeasured faces using lines, axes or declared OpenType tags.
    Every supplied line is shaped. Matching a name does not establish visual similarity.
    Omit all conditions for inventory counts. Pass a source_id to font_options to try settings."""
    import tools
    from agent_tools import validate_lines, validate_tags, measure, Unverified

    store = get(tools.library())
    if store is None:
        raise LookupError(
            "Build the source catalogue with font_catalogue.py --db <database> <font folders>."
        )
    if not 1 <= k <= 25 or offset < 0:
        raise LookupError("Use k from 1 to 25 and a nonnegative offset.")
    if lines is not None:
        validate_lines(lines)
    validate_tags((axes or []) + (opentype_features or []))
    if axes and variable is False:
        raise LookupError("Variable axes require a variable face.")
    query = (query or "").strip()
    if not (query or lines or axes or opentype_features or variable is not None):
        counts = dict(
            store.db.execute("select status,count(*) from sources group by status")
        )
        return dict(
            files=counts,
            distinct_faces=store.db.execute("select count(*) from faces").fetchone()[0],
            linked_to_visual_index=len(store.ids),
            visual_generation_current=store.current,
        )
    result = []
    skipped = 0
    matches = 0
    for row in store.rows(
        query, variable, include_trials, axes, opentype_features, lines or []
    ):
        try:
            face = store.face(row["uid"])
            proof = (
                measure(face, lines, opentype_features or [], False) if lines else {}
            )
        except (LookupError, Unverified, OSError, ValueError, RuntimeError):
            skipped += 1
            continue
        matches += 1
        if matches <= offset:
            continue
        if len(result) == k:
            break
        copies = store.db.execute(
            "select count(*) from sources where sha=?", (row["sha"],)
        ).fetchone()[0]
        result.append(
            dict(
                name=face["name"],
                family=face["family"],
                weight_class=face["weight_class"],
                **(
                    {
                        "path": face["path"],
                        "face_index": face["face_index"],
                        "tags": face["caps"]["gsub"],
                    }
                    if query == row["uid"]
                    else {}
                ),
                style=face["style"],
                source_id=row["uid"],
                aliases=copies - 1,
                version=row["version"],
                postscript=row["ps"],
                format=Path(face["path"]).suffix,
                axes=face["caps"]["axes"],
                codepoints=row["points"],
                measured=store.current
                and store.db.execute(
                    "select 1 from measured where uid=?", (row["uid"],)
                ).fetchone()
                is not None,
                **proof,
            )
        )
    return dict(
        status="ok" if result else "no_match",
        results=result,
        skipped=skipped,
        next_offset=offset + k if matches > offset + k else None,
        include_trials=include_trials,
    )
