"""Small, synthetic fonts. No pre-existing font files or indexes needed."""

from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTCollection, TTFont

import fontsim
import tools
import font_catalogue as build
import catalogue_store as store
import font_options
import agent_tools


def write_font(path, chars):
    b = FontBuilder(1000, isTTF=True)
    cmap = {ord(c): "u%04x" % ord(c) for c in chars}
    names = [".notdef", *cmap.values()]
    b.setupGlyphOrder(names)
    b.setupCharacterMap(cmap)
    glyphs = {}
    for name in names:
        p = TTGlyphPen(None)
        p.moveTo((20, 0))
        p.lineTo((20, 700))
        p.lineTo((300, 700))
        p.lineTo((300, 0))
        p.closePath()
        glyphs[name] = p.glyph()
    b.setupGlyf(glyphs)
    b.setupHorizontalMetrics({n: (400, 20) for n in names})
    b.setupHorizontalHeader(ascent=800, descent=-200)
    b.setupNameTable(
        dict(
            familyName="Fixture",
            styleName="Regular",
            fullName="Fixture",
            psName="Fixture-Regular",
        )
    )
    b.setupOS2()
    b.setupPost()
    b.save(path)


class CatalogueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "fonts"
        self.folder.mkdir()
        self.font = self.folder / "fixture.ttf"
        self.db = self.root / "test.db"
        write_font(self.font, "aé서울")
        with closing(sqlite3.connect(self.db)) as db:
            db.execute(
                "create table fonts(id integer primary key,path text,face_index int,full_name text)"
            )
            db.execute("insert into fonts values(7,?,0,'Fixture')", (str(self.font),))
            db.commit()
        self.lib = SimpleNamespace(
            fonts=[{}], pos={7: 0}, generation=fontsim.database_generation(self.db)
        )
        self.enterContext(patch.object(fontsim, "DB_PATH", self.db))
        self.enterContext(patch.object(tools, "library", return_value=self.lib))
        self.addCleanup(self.close)

    def close(self):
        if getattr(self.lib, "catalogue", None):
            self.lib.catalogue.db.close()

    def test_identity_refresh_and_atomic_swap(self):
        copy = self.folder / "alias.ttf"
        shutil.copyfile(self.font, copy)
        other = self.folder / "alternate.ttf"
        write_font(other, "aX")
        (self.folder / "bad.otf").write_bytes(b"garbage")
        (self.folder / "legacy.eot").write_bytes(b"legacy")
        stats = build.build(self.db, [self.folder], 1)
        self.assertEqual(
            (stats["linked"], stats["faces"], stats["unsupported"], stats["failed"]),
            (1, 2, 1, 1),
        )
        a = store.get(self.lib)
        original = a.ids[7]
        self.assertTrue(a.mask(["e\u0301", "서울"])[0])
        self.assertFalse(a.mask(["X"])[0])
        self.assertEqual(store.catalogue_fonts(original)["results"][0]["aliases"], 1)
        self.assertEqual(len(store.catalogue_fonts("Fixture")["results"]), 2)
        with self.assertRaises(LookupError):
            build.build(self.db, [self.root / "missing"], 1)
        self.assertIs(a, store.get(self.lib))
        write_font(self.font, "abc")
        stats = build.build(self.db, [], 1)
        self.assertEqual(stats["scanned"], 2)
        self.assertEqual(stats["linked"], 0)
        b = store.get(self.lib)
        self.assertFalse(b.mask(["a"])[0])
        self.assertEqual(b.face(original)["path"], str(copy))
        self.assertEqual(len(store.catalogue_fonts(lines=["abc"])["results"]), 1)

    def test_collection_and_compressed_source(self):
        other = self.folder / "other.otf"
        write_font(other, "ae\u0301")
        collection = TTCollection()
        collection.fonts = [TTFont(self.font), TTFont(other)]
        collection.save(self.folder / "set.ttc")
        collection.close()
        with TTFont(other) as tt:
            tt.flavor = "woff2"
            tt.save(self.folder / "compressed.woff2")
        build.build(self.db, [self.folder], 1)
        cat = store.get(self.lib)
        matches = store.catalogue_fonts("Fixture", lines=["é"], k=10)["results"]
        self.assertEqual(len(matches), 5)
        ids = [r["source_id"] for r in matches if r["format"] == ".ttc"]
        self.assertEqual({uid.split(":")[1] for uid in ids}, {"0", "1"})
        web = next(r for r in matches if r["format"] == ".woff2")
        self.assertTrue(
            agent_tools.measure(cat.face(web["source_id"]), ["a"], [], False)
        )

    def test_query_isolation_and_defaults(self):
        self.assertIsNone(store.get(self.lib))
        build.build(self.db, [self.folder], 1)
        with self.assertRaises(RuntimeError):
            with tools.matching_text(["q"]) as mask:
                self.assertFalse(mask.any())
                with tools.matching_text(["a"]):
                    self.assertTrue(tools._eligible.get().all())
                self.assertIs(tools._eligible.get(), mask)
                raise RuntimeError
        self.assertIsNone(tools._eligible.get())
        self.lib.generation = None
        self.lib.catalogue_generation = None
        with tools.matching_text(["a"]) as mask:
            self.assertIsNone(mask)

    def test_axis_bounds_and_conflicts(self):
        spec = {"wdth": dict(min=50, max=110, default=100)}
        self.assertIn(dict(wdth=100), font_options._settings(spec, {}, "wdth"))
        for axes, tag in [
            ({"x": 1}, None),
            ({"wdth": np.nan}, None),
            ({"wdth": 90}, "wdth"),
            ({}, "wght"),
        ]:
            with self.assertRaises(LookupError):
                font_options._settings(spec, axes, tag)


if __name__ == "__main__":
    unittest.main()
