"""Regression tests for active follow-up, confidence and optional constraint ordering."""

from unittest import TestCase
from unittest.mock import patch
import numpy as np
import recognition_active as active
import recognition_paragraph as para
import recognition as rec


class ActiveTests(TestCase):
    def test_excludes_seen_and_absent(self):
        a = np.zeros((36, 36), np.float32)
        b = np.ones_like(a)
        with patch.object(
            active,
            "_drawings",
            side_effect=[
                dict(A=(b, 0), B=(a, 0), c=(b, 0), d=(b, 0)),
                dict(A=(a, 0), B=(b, 0), c=(a, 0)),
            ],
        ):
            output = active.suggest("a", [dict(score=0.9), dict(score=0.9)], "ABcd")
        self.assertEqual(output["text"], "Bc")
        self.assertEqual(output["eligible"], "Bc")
        self.assertIsNone(active.suggest("abc", [dict(score=1)], "XYZ"))
        self.assertIsNone(active.suggest("abc", [{}, {}], "ABC"))

    def test_disagreement_and_diversity(self):
        scores = [0.9, 0.9, 0.9]
        distances = np.array([[0.4, 0.4, 0], [0.39, 0.39, 0], [0, 0.3, 0.3], [0, 0, 0]])
        picks = active.choose("abcd", distances, scores, 2)
        self.assertEqual([x["letter"] for x in picks], ["a", "c"])
        self.assertFalse(active.choose("ab", np.zeros((2, 3)), scores))
        self.assertEqual(len(active.choose("Aa", distances[:2], scores)), 1)

    def test_unavailable_calibration(self):
        for arg in [
            ("All", 80, 0.91),
            ("Body", 14, 0.91),
            ("Body", 80, 0.25),
            ("BOOk", 80, 0.91),
        ]:
            self.assertNotIn("close", active.confidence(*arg))
        self.assertNotIn("close", active.confidence("Body", 80, 0.91, default=False))
        import json

        model = dict(
            n=10,
            low=0.8,
            high=1,
            mean=0.9,
            sd=0.03,
            first=dict(intercept=1, slope=0.5),
            both=dict(intercept=0, slope=0.5),
        )
        with patch("pathlib.Path.is_file", return_value=False):
            self.assertEqual(
                active.confidence("Glyph", 80, 0.88)["status"], "not_calibrated"
            )
        with (
            patch("pathlib.Path.is_file", return_value=True),
            patch("pathlib.Path.read_text", return_value=json.dumps(model)),
        ):
            x, y = [active.confidence("Glyph", 80, s) for s in (0.87, 0.94)]
        self.assertLess(x["close"], y["close"])
        self.assertLess(y["close_both"], y["close"])

    def test_layout_requires_line_breaks(self):
        with self.assertRaisesRegex(LookupError, "line breaks"):
            rec.analyze(
                "unused",
                "abc",
                paragraph="All one line",
                column_width_px=240,
                paragraph_ranking=True,
            )
        for v in ["9", "", "a" * 129]:
            with self.assertRaisesRegex(LookupError, "available_glyphs"):
                rec.analyze("unused", "abc", available_glyphs=v)

    def test_paragraph_keeps_scores(self):
        def candidate(same, score):
            return dict(
                similarity=score,
                paragraph=dict(
                    status="measured",
                    overflow=False,
                    breaks=dict(matched=3 if same else 1, expected=3, predicted=3),
                ),
            )

        x = [candidate(False, 0.91), candidate(True, 0.90), candidate(True, 0.80)]
        self.assertEqual(para.rank_by_breaks(x), [1, 0, 2])
        self.assertEqual(x[1]["similarity"], 0.90)
        x[1]["paragraph"]["overflow"] = True
        self.assertEqual(para.rank_by_breaks(x)[0], 0)
        x[0]["paragraph"] = {"status": "unverified"}
        self.assertEqual(para.rank_by_breaks(x)[0], 2)
