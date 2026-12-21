"""Small scorer fixtures independent of the dataset and model downloads."""

import unittest

from trace_ssr.metrics import score, summary


class TraceScoreTest(unittest.TestCase):
    def test_strict_class_accuracy(self):
        for task in ("C-STANCE", "FOMC"):
            with self.subTest(task=task):
                report = score(task, ["A", "B because", "c", "", " B"], ["A", "B", "C", "A", "B"])
                self.assertEqual(report, {"score": 20.0, "accuracy": 20.0})

    def test_numglue_uses_exact_short_answers(self):
        # The cm split also has word answers. Avoid numeric parsing or substring matches.
        self.assertEqual(score("NumGLUE-cm", ["Friday", "21"], ["Friday", "1"])["score"], 50.0)
        self.assertEqual(score("NumGLUE-ds", ["1.00", "2.3"], ["1", "2.3"])["score"], 50.0)

    def test_scienceqa_scores_letter_and_handles_empty_prediction(self):
        refs = ["B\nThis is the rationale."] * 4
        report = score("ScienceQA", ["B", "B\nOther", "", "C\nThis is the rationale."], refs)
        self.assertEqual(report["accuracy"], 50.0)

    def test_py150_code_literals_and_line_rounding(self):
        report = score(
            "Py150",
            ["<NUM_LIT>", "x = <STR_LIT:ab>", "abc", ""],
            ["0", "x = ab", "abd", "z"],
        )
        self.assertEqual(report["similarity"], (100 + 100 + 67 + 0) / 4)

    def test_rouge_l_includes_empty_predictions(self):
        # Both texts share two of their three unique words in order.
        report = score("MeetingBank", ["a b c", ""], ["a b d", "a b c"])
        self.assertAlmostEqual(report["rouge-L"], 100 / 3, places=5)

    def test_sari_with_and_without_repetition(self):
        # Single-reference fixtures verified with datasets 2.13.1's SARI metric.
        for src, pred, ref, expected in (
            (
                "The CAT sat on the mat.",
                "The cat is on the mat.",
                "The cat sat.",
                25.83333333333333,
            ),
            ("x x y z x y", "x x y y", "x y x z", 50.69444444444444),
            ("A B C D", "A B", "A B", 100.0),
        ):
            with self.subTest(source=src):
                result = score("20Minuten", [pred], [ref], sources=[src])
                self.assertAlmostEqual(result["sari"], expected)
                self.assertEqual(result["score"], result["sari"])

    def test_stage_summary(self):
        matrix = [[80], [95, 50], [60, 55, 80]]
        self.assertEqual(summary(matrix[:1]), {"OP": 80, "BWT": 0.0, "BWT_eq3": 0.0})
        self.assertEqual(summary(matrix[:2]), {"OP": 72.5, "BWT": 15, "BWT_eq3": 7.5})
        # Use the first score of each earlier task, even if it later improved.
        self.assertEqual(summary(matrix), {"OP": 65, "BWT": -7.5, "BWT_eq3": -5})

    def test_trace_table_8_aggregation(self):
        # Only the diagonal and final scores enter OP and BWT. Table 8 gives
        # 0.487 and -0.083 in proportions, rounded to three decimal places.
        diagonal = [50.0, 73.5, 52.3, 58.0, 76.4, 38.3, 58.2]
        matrix = [[0.0] * i + [value] for i, value in enumerate(diagonal)]
        matrix.append([45.4, 60.9, 45.7, 51.2, 63.7, 27.2, 54.8, 40.8])
        report = summary(matrix)
        self.assertAlmostEqual(report["OP"] / 100, 0.487, places=3)
        self.assertAlmostEqual(report["BWT"] / 100, -0.083, places=3)
        self.assertAlmostEqual(report["BWT_eq3"], -7.225)

    def test_invalid_triangles(self):
        for matrix in ([], [[]], [[101]], [[float("nan")]], [[1], [1]], [[-1]]):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                summary(matrix)

    def test_invalid_inputs(self):
        for args in (
            ("other", ["A"], ["A"]),
            ("C-STANCE", [], []),
            ("C-STANCE", ["A"], ["A", "B"]),
            ("Py150", ["a"], [""]),
            ("20Minuten", ["a"], ["b"]),
            ("20Minuten", ["a"], ["b"], [""]),
            ("20Minuten", ["a"], ["b"], ["a", "b"]),
        ):
            with self.subTest(inputs=args), self.assertRaises(ValueError):
                score(*args)
        with self.assertRaises(TypeError):
            score("FOMC", [None], ["A"])
        with self.assertRaises(TypeError):
            score("FOMC", "A", "A")


if __name__ == "__main__":
    unittest.main()
