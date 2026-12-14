"""Small contract and cache tests with no local font collection required."""

from pathlib import Path
import difflib
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np

import fontsim
import tools
import agent_tools


class AgentTests(unittest.TestCase):
    def test_fixed_size(self):
        result = fontsim.fixed_size_features(
            dict(xh_ratio=0.8, cap_x_frac=0.75, width_n=1, width_o=1.1, stem=0.2)
        )
        self.assertAlmostEqual(result["advance_no_em"], 0.63)
        self.assertAlmostEqual(result["stem_em"], 0.12)
        self.assertTrue(np.isnan(fontsim.fixed_size_features({})["stem_em"]))

    def test_name_prefilter(self):
        labels = [
            "Abc New",
            "New",
            "François",
            "Frank",
            "Bianca",
            "Fjord",
            "ſ",
            "Quick",
            "Alphabet",
            "A New",
        ]
        fonts = [dict(name=n, family=n, italic=False) for n in labels]
        self.addCleanup(fontsim._NAME_INDEX.pop, id(fonts), None)
        for q in [
            "",
            "a new",
            "François".lower(),
            "abc",
            "fiord",
            "ſ",
            "Francois".lower(),
        ]:
            self.assertEqual(
                fontsim.close_names(fonts, q, 5),
                difflib.get_close_matches(q, [n.lower() for n in labels], n=5),
            )

    def test_bad_requests(self):
        for kw in [
            dict(criteria={"bogus": True}),
            dict(change={"stem": "more"}),
            dict(lines=["a"], max_em=[1, 2]),
            dict(require_effect=["smcp"]),
            dict(hold={"stem": -1}),
            dict(min_change_pct=3),
        ]:
            with self.assertRaises(LookupError):
                agent_tools.shortlist(**kw)

    def test_pair_scoring(self):
        def face(name, x):
            return dict(family=name, features=dict.fromkeys(tools.PAIR_FEATURES, x))

        lib = unittest.mock.Mock()
        lib.scale.return_value = 1
        first = face("One Serif", 1)
        own = face("One Sans", 2)
        other = face("Other Sans", 1)
        pool = tools._PartnerPool([other, own])
        self.assertIs(tools._best_partner(lib, first, pool)[1], own)
        self.assertIsNone(tools._best_partner(lib, first, tools._PartnerPool([first])))

    def test_persisted_glyphs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"FONTSIM_GLYPH_CACHE": tmp}
        ):
            db = sqlite3.connect(Path(tmp) / "library.db")
            self.addCleanup(db.close)
            self.addCleanup(fontsim._GLYPH_CACHE.clear)
            db.execute("create table glyphs(font_id integer,glyph text,vec blob)")
            raw = np.random.default_rng(7).integers(0, 256, (4, 2304), dtype=np.uint8)
            db.executemany(
                "insert into glyphs values(?,?,?)",
                [(i, c, zlib.compress(x)) for i, x in enumerate(raw) for c in "agRq"],
            )
            db.commit()
            before = fontsim.glyph_similarity(db, 0, "g")
            fontsim._GLYPH_CACHE.clear()
            with patch.object(
                fontsim.zlib, "decompress", side_effect=AssertionError("not mapped")
            ):
                self.assertEqual(before, fontsim.glyph_similarity(db, 0, "g"))
            db.execute(
                "update glyphs set vec=? where font_id=1", (zlib.compress(raw[0]),)
            )
            db.commit()
            self.assertAlmostEqual(fontsim.glyph_similarity(db, 0, "g")[1], 1, places=5)
            for c in "agRq":
                fontsim.glyph_matrix(db, c)
            self.assertLessEqual(len(list(Path(tmp).glob("glyph-*.npy"))), 3)
            self.assertLessEqual(len(fontsim._GLYPH_CACHE), 3)


if __name__ == "__main__":
    unittest.main()
