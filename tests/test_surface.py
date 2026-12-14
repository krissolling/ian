"""Raster evidence, candidate validation, and fitting without target font metadata."""

import sqlite3
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from agent_tools import Unverified
import recognition as rec
import recognition_surface as surface


class SurfaceTests(TestCase):
    def test_texture_and_stencil(self):
        solid = np.full((84, 84), 255, np.uint8)
        pitted = solid.copy()
        pitted[5:-4:6, 5:-4:6] = 0
        self.assertGreater(
            surface.strength(surface.measure(pitted)),
            surface.strength(surface.measure(solid)),
        )
        ring = solid.copy()
        ring[16:-16, 16:-16] = 0
        stencil = ring.copy()
        stencil[:, 41:43] = 0

        def traits(m):
            return dict(zip(surface.FIELDS, surface.measure(m), strict=True))

        a, b = traits(ring), traits(stencil)
        self.assertGreater(a["counters"], b["counters"])
        self.assertGreater(b["channels"], a["channels"])
        self.assertGreater(b["fragments"], a["fragments"])

    def test_different_letter_groups(self):
        boxes = np.array([[0, 0, 10, 24], [12, 6, 22, 24], [23, 6, 34, 29]])
        self.assertEqual(list(surface.axis_motion(boxes, "Hog")[:2]), [0, 0])
        boxes[1, 1::2] += 5
        self.assertTrue((surface.axis_motion(boxes, "Hog")[:2] > 0).all())

    def test_filtered_cache_order(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "fonts.db"
            con = sqlite3.connect(db)
            con.executescript(
                "CREATE TABLE fonts (id INTEGER PRIMARY KEY); INSERT INTO fonts VALUES(10),(19),(44);"
            )
            con.close()
            path = Path(tmp) / "data.npy"
            bank = np.zeros((3, len(surface.PROBES), len(surface.FIELDS)), np.float32)
            bank[0] = np.nan
            bank[2] = 3
            np.save(path, bank)
            with patch.object(surface, "build", return_value=path):
                data = surface.load(db, [dict(id=44), dict(id=10)])
            self.assertTrue((data[0] == 3).all())
            self.assertTrue(np.isnan(data[1]).all())

    def test_extra_copy(self):
        fresh = surface.challenge(["MINA", "BY"])
        self.assertTrue(fresh.isupper())
        self.assertFalse(set(fresh) & set("MINABY"))
        for invalid in (" ", "A!", "a" * 65):
            with self.assertRaisesRegex(LookupError, "validation text"):
                rec.analyze("unused", "abc", validation_text=invalid)
        with patch("agent_tools.open_font"), patch("freetype.Face"), patch(
            "agent_tools.shape", side_effect=Unverified("missing glyphs")
        ):
            with self.assertRaises(Unverified):
                surface.check_word(
                    dict(path="unused", face_index=0), {}, {}, "Fresh", []
                )

    def test_fitted_size_and_height_are_translation_invariant(self):
        source = np.array([[10, 20], [210, 120]])
        design = np.array([[-20, 0], [980, 600]])
        for offset in [0, 30]:
            self.assertEqual(
                rec.ink_fit(source + offset, design - offset, 1000),
                dict(size_px=200, height_change_pct=20),
            )
        self.assertIsNone(rec.ink_fit(source, [], 1000))
