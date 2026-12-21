"""Offline checks for SSR input synthesis. No model or TRACE download required."""

from unittest import TestCase

import numpy as np

from trace_ssr.synthesis import _representatives, science_choices, synthesize


def examples(prefix="Choose A, B or C.\nText:\n", suffix="\nStance:"):
    return [
        {"prompt": prefix + body + suffix, "answer": "A"}
        for body in ("first example", "second example", "third example")
    ]


class SynthesisTests(TestCase):
    def test_packed_pair_filtering_and_refinement_boundary(self):
        rows = examples()
        completions = iter(
            [
                " FIRST  Example\nOutput: A\n\nInput: Unfinished",
                (
                    " lower rates\nOutput: B\n\nInput: Lower Rates\nOutput: C\n\n"
                    "Input: Higher rates\nOutput: untrusted label"
                ),
            ]
        )

        def generate(icl):
            self.assertTrue(icl.startswith("Choose A, B or C."))
            self.assertTrue(icl.endswith("Input:"))
            self.assertEqual(icl.count("Output: A"), 2)
            return next(completions)

        found = synthesize(
            "FOMC",
            rows,
            generate,
            seed=2,
            demo_count=3,
            count=2,
            pool_size=2,
            max_attempts=2,
        )
        self.assertCountEqual(
            found,
            [f"Choose A, B or C.\nText:\n{x}\nStance:" for x in ("lower rates", "Higher rates")],
        )

    def test_scienceqa_question_specific_letters(self):
        prefix = "Explain.\n\nQuestion:\n"
        suffix = "\n\nAnswer:"
        body = "Which?\n\nHint:\nRead the examples.\n\nChoices:\nA. One\nline two\nB. Two"
        self.assertEqual(science_choices(prefix + body + suffix), ("A", "B"))
        self.assertEqual(science_choices(body + "\nC. Three"), ("A", "B", "C"))
        with self.assertRaises(ValueError):
            science_choices(body + "\nD. Four")
        rows = examples(prefix, suffix)
        continuation = f" Incomplete?\n\nChoices:\nA. Yes\nOutput: A\n\nInput: {body}\nOutput: B"
        result = synthesize(
            "ScienceQA",
            rows,
            lambda _: continuation,
            count=1,
            seed=8,
            pool_size=1,
            max_attempts=1,
        )
        self.assertEqual(result, [prefix + body + suffix])

    def test_stance_requires_object(self):
        rows = examples("任务\n文本：\n", "\n态度：")
        result = synthesize(
            "C-STANCE",
            rows,
            lambda _: " 无对象\nOutput: C\n\nInput: 观点\n对象：\n活动\nOutput: B",
            count=1,
            pool_size=1,
            max_attempts=1,
            seed=1,
        )
        self.assertEqual(result, ["任务\n文本：\n观点\n对象：\n活动\n态度："])

    def test_context_limit_and_code_suffix(self):
        for task, prefix, suffix in (
            ("MeetingBank", "Summarize\nMeeting transcripts:\n", "\nSummary:"),
            ("Py150", "<s> ", " <EOL>"),
        ):
            rows = [
                {
                    "prompt": prefix + f"x{i}" + "w" * 10000 + f"y{i}" + suffix,
                    "answer": "value",
                }
                for i in range(2)
            ]

            def generate(icl, task=task, prefix=prefix, suffix=suffix):
                self.assertLessEqual(len(icl), 400)
                self.assertIn("y1" if task == "Py150" else "x1", icl)
                return " " + prefix + "novel" + suffix + "\nOutput: disposable"

            result = synthesize(
                task,
                rows,
                generate,
                count=1,
                seed=3,
                pool_size=1,
                fits=lambda icl: len(icl) <= 400,
            )
            self.assertEqual(result, [prefix + "novel" + suffix])

    def test_no_silent_fallback(self):
        attempts = []
        with self.assertRaisesRegex(RuntimeError, r"0/2"):
            synthesize(
                "FOMC",
                examples(),
                lambda q: attempts.append(q) or "truncated",
                count=1,
                max_attempts=3,
                seed=3,
            )
        self.assertEqual(len(attempts), 3)
        with self.assertRaises(ValueError):
            synthesize("FOMC", examples()[:1], None, count=1, seed=3)

    def test_selection_preserves_proportions_and_chooses_centers(self):
        x = [[1, 0], [1, 0.1], [1, -0.1], [-1, 0], [-1, 0.1], [-1, -0.1]]
        self.assertCountEqual(_representatives(x, 2, 2, 42), [0, 3])
        self.assertEqual(len(set(_representatives(x, 3, 2, 42))), 3)
        self.assertEqual(_representatives([[1, 1]] * 5, 3, 20, 42), [0, 1, 2])
        for bad in ([[0, 0]], [[0, np.nan]]):
            with self.assertRaises(ValueError):
                _representatives(bad, 1, 1, 1)

    def test_seed_and_encoder_protocol(self):
        def run():
            completions = iter(f" input {n}\nOutput: C" for n in range(4))

            def encode(texts):
                self.assertEqual(texts, [f"input {n}" for n in range(4)])
                return np.eye(4)

            return synthesize(
                "FOMC",
                examples(),
                lambda _: next(completions),
                count=2,
                seed=3,
                encode=encode,
                clusters=2,
            )

        self.assertEqual(run(), run())
        self.assertEqual(len(set(run())), 2)
