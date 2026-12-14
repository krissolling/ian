"""Regression tests for screenshot parsing, scoring and the local letter cache."""

import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import recognition as R
import recognition_index as I


class RecognitionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.img = self.folder / "fixture.png"

    def draw(self, inverse=False, bridge=False):
        paper, ink = (0, 255) if inverse else (255, 0)
        page = Image.new("L", (170, 110), paper)
        d = ImageDraw.Draw(page)
        d.rectangle((32, 22, 53, 72), fill=ink)
        d.rectangle((61, 22, 87, 72), fill=ink)
        if bridge:
            d.rectangle((52, 44, 62, 45), fill=ink)
        d.text((10, 88), "Name outside the test", fill=ink)
        page.save(self.img)

    def test_region_and_polarity(self):
        for inverse in (False, True):
            self.draw(inverse)
            obs, reason = R.extract(self.img, "ab", [11, 9, 150, 83])
            self.assertEqual(reason, "columns")
            self.assertEqual([g.box for g in obs], [(32, 22, 54, 73), (61, 22, 88, 73)])
            self.assertEqual(obs[0].ink.min(), 255)

    def test_bridge_and_cuts(self):
        self.draw(bridge=True)
        rect = [11, 9, 150, 83]
        self.assertEqual(R.extract(self.img, "ab", rect)[1], "estimated")
        letters, reason = R.extract(self.img, "ab", rect, [57])
        self.assertEqual(reason, "manual")
        self.assertEqual(letters[0].box[2], 57)
        for cuts in [[9], [160], [20, 45]]:
            with self.assertRaises(LookupError):
                R.extract(self.img, "ab", rect, cuts)

    def test_decline(self):
        self.draw()
        for text, region in [
            ("ü", None),
            ("abc", [0, 0, 0, 0]),
            ("a", [0, 0, 100, 15]),
            ("a", [10, 10, 140, 83]),
            (" ", None),
        ]:
            with self.assertRaises(LookupError):
                R.extract(self.img, text, region)

    def test_sparse_and_solid(self):
        self.draw()
        letters, _ = R.extract(self.img, "ab", [10, 10, 140, 83])
        data = np.zeros((len(I.CHARS), 2), I.DT)
        data["box"][:, 0, :2] = [22, 51]
        data["image"][:, 0] = 255
        s = R._rough(letters, data)
        self.assertTrue(0 < s[0] <= 1 and np.isneginf(s[1]))
        self.assertTrue(R._same_drawing(data[:, 0], data[:, 0]))
        self.assertFalse(R._same_drawing(data[:, 0], data[:, 1]))

    def test_verdict(self):
        self.draw()
        line = R.Line(
            "abcd", *R.extract(self.img, "abcd", [10, 10, 140, 83], [43, 57, 73])
        )
        best = dict(score=0.99, per=[dict(score=0.99, ink=0.98, error=0.3)])
        self.assertEqual(R.verdict([line], [best, dict(score=0.98)]), "ambiguous")
        self.assertEqual(
            R.verdict([line], [best, dict(score=0.8)]), "strong_visual_match"
        )
        line.method = "estimated"
        self.assertEqual(
            R.verdict([line], [best, dict(score=0.8)]), "alternatives_only"
        )

    def test_corner_construction(self):
        y, x = np.indices((64, 64))
        solid = np.ones((64, 64), float)
        circle = (x - 31.5) ** 2 + (y - 31.5) ** 2 <= 32**2
        diagonal = x + y >= 23
        steps = (x // 10 + y // 10) >= 2
        self.assertEqual(R.geometry.profile(solid).corners, ("square",) * 4)
        self.assertEqual(R.geometry.profile(circle).corners, ("rounded",) * 4)
        self.assertEqual(R.geometry.profile(diagonal).corners[0], "chamfered")
        self.assertEqual(R.geometry.profile(steps).corners[0], "stepped")
        flare = abs(x - 31.5) < 10 + np.maximum(0, 7 - y)
        self.assertEqual(R.geometry.profile(flare).ends, ("flared", "flat"))
        slot = solid.copy()
        slot[:35, 25:39] = 0
        self.assertEqual(R.geometry.profile(slot).inner, "flat slot")
        slot[(x - 31.5) ** 2 + (y - 34) ** 2 < 49] = 0
        self.assertEqual(R.geometry.profile(slot).inner, "rounded slot")

    def test_variant_grid(self):
        axes = [
            dict(tag="wght", min=100, max=900, default=400),
            dict(tag="wdth", min=75, max=100, default=100),
        ]
        grid = [s for s in R.variants.instances(axes) if s]
        self.assertIn({"wght": 900}, grid)
        self.assertIn({"wdth": 75, "wght": 900}, grid)
        self.assertEqual(len(grid), len({tuple(sorted(v.items())) for v in grid}))
        self.assertNotIn({"wght": 400}, grid)

    def test_inactive_style_sets_do_not_enter_ranking(self):
        from types import SimpleNamespace

        data = np.zeros((len(I.CHARS), 1), I.DT)
        data["box"][:, :, 0:2] = 50
        data["image"][:] = 160
        changes = np.zeros(1, R.variants.SUB)
        changes["glyph"] = data[0, 0]
        changes["glyph"]["image"] = 255
        dummy = SimpleNamespace(
            meta=[None, None],
            parent=[0, 0],
            variable=np.array([], dtype=int),
            changes={"u": changes},
        )
        query = R.Letter("u", (0, 0, 50, 50), np.full((50, 50), 255, np.uint8))
        scores, active = R._proposals([query], data, dummy)
        self.assertEqual(active.tolist(), [True, True, False])
        self.assertGreater(scores[1], scores[0])

    def test_review_order(self):
        review = R.recognition_review
        saved = {
            "results": [
                {"name": "one", "axes": {"wght": 900}},
                {"name": "two", "features": ["ss01"]},
            ],
            "status": "alternatives_only",
        }
        with patch.dict(review._reviews, {"id": (saved, {"A": 1, "B": 0})}):
            out = review.rank_font_matches(
                "id", ["a"], "direction", "The corners look closer."
            )
            self.assertEqual(out["results"][0]["engine_rank"], 2)
            self.assertEqual(out["results"][0]["features"], ["ss01"])
            self.assertEqual(out["results"][1]["axes"], {"wght": 900})
            self.assertNotIn("engine_rank", saved["results"][0])
            for order in [["A", "A"], ["X"], []]:
                with self.assertRaises(LookupError):
                    review.rank_font_matches("id", order, "close", "reason")
            self.assertEqual(
                review.rank_font_matches("id", [], "none", "Wrong style.")[
                    "recommended"
                ],
                [],
            )

    def test_cache_isolation(self):
        with patch.dict(os.environ, {"FONTSIM_SCREEN_CACHE": str(self.folder)}):
            db = self.folder / "test.db"
            with sqlite3.connect(db) as c:
                c.execute(
                    "create table fonts(id integer primary key,path text,face_index integer)"
                )
                c.execute("insert into fonts values(4,'absent.ttf',0)")
            path = I.build(db, 1)
            self.assertFalse(I.load(path, 1)["image"].any())
            path.write_bytes(b"incomplete")
            self.assertEqual(I.build(db, 1), path)
            with sqlite3.connect(db) as c:
                c.execute("insert into fonts values(7,'absent2.ttf',0)")
            newer = I.build(db, 1)
            self.assertNotEqual(path, newer)
            self.assertFalse(path.exists())
            self.assertEqual(I.load(newer, 2).shape, (62, 2))


if __name__ == "__main__":
    unittest.main()
