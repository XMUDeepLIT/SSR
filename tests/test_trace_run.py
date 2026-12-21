"""End-to-end tiny CPU sequence with invented rows, no pretrained weights or TRACE data."""

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from test_trace_model import tiny_checkpoint
from transformers import AutoTokenizer, RobertaConfig, RobertaModel

from trace_ssr import model, run
from trace_ssr.data import TASKS
from trace_ssr.synthesis import _FRAMES


def body(task, value):
    if task == "C-STANCE":
        return value + "\n对象：\nsubject"
    if task == "ScienceQA":
        return value + "\n\nChoices:\nA. Yes\nB. No"
    return value


def fixture(root):
    counts = {}
    for task in TASKS:
        left, right = _FRAMES[task]
        (root / task).mkdir(parents=True)
        counts[task] = {"train": 2, "test": 1}
        for split, n in counts[task].items():
            rows = [
                {"prompt": task + left + body(task, f"{split} {j}") + right, "answer": "A"}
                for j in range(n)
            ]
            (root / task / (split + ".json")).write_text(json.dumps(rows), encoding="utf-8")
    return counts


class SequenceTest(TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old)
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(redirect_stdout(StringIO()))
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.folder / "rows"
        self.enterContext(patch.object(run, "verify", return_value=fixture(self.root)))

    def test_plan_never_loads_weights(self):
        out = self.folder / "dry"
        with patch.object(model, "load", side_effect=AssertionError):
            run.main(["--family", "gemma2", "--output", str(out)])
        self.assertFalse(out.exists())
        a = run.arguments(["--family", "llama31", "--size", "500"])
        self.assertEqual([x["replay"] for x in run.plan(a)["stages"]], list(range(0, 400, 50)))
        self.assertFalse(a.constrain_refinement or a.constrain_evaluation)

    def test_pinned_defaults_and_explicit_execution(self):
        for family in ("llama31", "gemma2"):
            args = ["--family", family, "--output", str(self.folder / "result")]
            cfg = run.arguments(args)
            self.assertEqual(len(cfg.revision), 40)
            self.assertEqual(len(cfg.encoder_revision), 40)
            self.assertFalse(cfg.execute)
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                run.arguments(args + ["--ex"])

    def test_sequence_and_recovery(self):
        for family in ("llama31", "gemma2"):
            with self.subTest(family=family):
                self.sequence(family)

    def sequence(self, family):
        out = self.folder / family
        base = tiny_checkpoint(self.folder / ("model-" + family), family)
        selection = ["--selection", "random"]
        if family == "gemma2":
            # Use a local RoBERTa with real pooling to exercise the default encoder path.
            encoder = self.folder / "tiny-encoder"
            config = RobertaConfig(
                vocab_size=260,
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=24,
                pad_token_id=0,
            )
            RobertaModel(config).save_pretrained(encoder)
            AutoTokenizer.from_pretrained(base).save_pretrained(encoder)
            selection = ["--encoder", str(encoder)]
        args = run.arguments(
            [
                "--family",
                family,
                "--model-path",
                str(base),
                "--data",
                str(self.root),
                "--epochs",
                "1",
                "--batch-size",
                "3",
                "--memory",
                "1",
                *selection,
                "--output",
                str(out),
                "--constrain-refinement",
                "--constrain-evaluation",
            ]
        )
        spec = run.plan(args)
        original_load, complete, train = (
            model.load,
            model.CausalSSR.complete,
            model.CausalSSR.train_stage,
        )
        observed, resumed = [], []

        def load(*a, **kwargs):
            engine = original_load(*a, **kwargs)
            engine.target_limit = 5
            resumed.append(kwargs.get("adapter"))
            return engine

        def generate(engine, ids, budget, *, sample=False):
            disabled = next(
                m.disable_adapters for m in engine.model.modules() if hasattr(m, "lora_A")
            )
            self.assertEqual(disabled, sample)
            if sample:
                # A tiny random LM cannot produce formatted demonstrations. Only
                # mock base-model outputs. Refinement and scoring use real forwards.
                prompt = engine.tokenizer.decode(ids, skip_special_tokens=True)
                self.assertNotIn("test ", prompt)
                task = TASKS[len(observed) - 1]
                return "\n\n".join(
                    f"Input: {body(task, x)}\nOutput: discard"
                    for x in ("first candidate", "second candidate")
                )
            return complete(engine, ids, budget)

        def train_stage(engine, rows, **kwargs):
            self.assertEqual(len(rows), 2 + len(observed))
            self.assertTrue(all("train " in r["prompt"] for r in rows[:2]))
            self.assertTrue(
                all("candidate" in r["prompt"] and r["answer"] != "discard" for r in rows[2:])
            )
            observed.append(len(rows))
            return train(engine, rows, **kwargs)

        with (
            patch.object(model, "load", load),
            patch.object(model.CausalSSR, "complete", generate),
            patch.object(model.CausalSSR, "train_stage", train_stage),
        ):
            with (
                patch.object(run, "evaluate", side_effect=InterruptedError),
                self.assertRaises(InterruptedError),
            ):
                run.run(args, spec, device="cpu")
            self.assertTrue((out / "01-C-STANCE/synthetic.json").exists())
            with self.assertRaisesRegex(ValueError, "resume"):
                run.run(args, spec, device="cpu")
            args.resume = True
            result = run.run(args, spec, device="cpu")
            self.assertEqual(run.run(args, spec, device="cpu"), result)
            with self.assertRaisesRegex(ValueError, "identical plan"):
                run.run(args, {**spec, "code": "changed"}, device="cpu")
        self.assertEqual(observed, list(range(2, 10)))
        self.assertEqual(resumed, [None, out / "01-C-STANCE/fit/adapter"])
        self.assertEqual([len(x) for x in result["matrix"]], list(range(1, 9)))
        self.assertEqual(len(list(out.glob("*/synthetic.json"))), 7)
        self.assertEqual(len(list(out.glob("*/*.predictions.json"))), 36)
