"""Text ranking, shape cues and source line-break comparison."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np

import recognition_paragraph as para
import recognition_text as text
from agent_tools import Unverified


class TextTest(TestCase):
    def test_apertures_and_counters(self):
        ring = np.full((64, 64), 255, np.uint8)
        ring[12:52, 12:52] = 0
        opened = ring.copy()
        opened[24:38, 40:] = 0
        a, b = text.local(ring), text.local(opened)
        self.assertGreater(a[2].sum(), b[2].sum())
        self.assertGreater(b[1].sum(), a[1].sum())
        self.assertGreater(a[3].sum(), b[3].sum())
        self.assertFalse(np.array_equal(a[4], b[4]))
        cross = np.zeros_like(opened)
        cross[26:38, :] = 255
        cross[:, 26:38] = 255
        self.assertGreater(text.local(cross)[5].sum(), 0)

    def test_unseen_alphabet_and_exclusions(self):
        chars = []

        def sample(font, ft, features, letters):
            chars.append(letters)
            return np.zeros((len(letters), 14, 14)), np.ones((len(letters), 3))

        items = [
            dict(score=0.9, face=dict(family=s), axes={}, features={})
            for s in ["a", "b", "c"]
        ]
        refs = [SimpleNamespace(line=SimpleNamespace(text=s)) for s in ["Aa", "Bc"]]
        with (
            patch.object(text, "settings", return_value=(None, None)),
            patch.object(text, "observed", return_value=[0.0] * 9),
            patch.object(text, "repertoire", side_effect=sample),
            patch("fontsim.family_root", side_effect=lambda x: x["family"]),
        ):
            features = text.measurements(refs, items)
        self.assertEqual(len(chars), 3)
        self.assertEqual(set(chars[0]), set(text.ALPHABET) - set("abcABC"))
        self.assertEqual(features[0][-1], 0)
        self.assertEqual(len(features[0]), len(text.METRICS))

    def test_learned_order_requires_opt_in(self):
        line = SimpleNamespace(
            text="Type",
            unique=list("Type"),
            style=SimpleNamespace(valid=True, texture=0, irregular=0),
        )
        rows = [dict(score=s, per=[dict(ink=0.85)]) for s in [0.87, 0.84]]
        x = np.zeros((2, len(text.METRICS)))
        x[:, 0] = [0.13, 0.16]
        x[0, text.METRICS.index("proportion")] = 0.25
        with (
            patch.object(text, "references"),
            patch.object(text, "measurements", return_value=x),
        ):
            text.rerank([line], rows, apply=False)
            self.assertEqual([r["score"] for r in rows], [0.87, 0.84])
            self.assertIn("alphabet", rows[0]["text_evidence"])
            import json

            weights = dict.fromkeys(text.METRICS, 0)
            weights.update(previous=1, proportion=1)
            with patch(
                "pathlib.Path.read_text", return_value=json.dumps(dict(weights=weights))
            ):
                text.rerank([line], rows, apply=True)
            self.assertEqual(rows[0]["text_evidence"]["previous"], 0.16)

    def test_paragraph_options(self):
        para.validate(None, None)
        para.validate("First line.\nNext line!", 200.0)
        for args in [
            (None, 5),
            ("a", None),
            ("   ", 40),
            ("a", float("nan")),
            ("a", -1),
            ("a" * 601, 2),
            ("A\tB", 1),
        ]:
            with self.assertRaises(LookupError):
                para.validate(*args)
        self.assertEqual(para.measure({}, "A", 20, None)["status"], "no_size_estimate")
        with patch.object(para, "settings", side_effect=Unverified("missing")):
            status = para.measure(dict(face={}, axes={}), "Copy", 20, dict(size_px=8))
            self.assertEqual(status["status"], "unverified")

    def test_word_wrap_checks_whole_lines(self):
        words = "A V more longword".split()
        lines = para.wrap(words, 2, lambda s: len(s) - int(s == "A V"))
        self.assertEqual(lines, ["A V", "more", "longword"])
        self.assertEqual(para.breaks(lines), {2, 3})
        self.assertEqual(para.breaks(["No wraps"]), set())
