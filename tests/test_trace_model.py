"""Offline smoke tests using miniature, randomly initialized causal LMs on CPU."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)

from trace_ssr.model import load


def tiny_checkpoint(path, family):
    """Write a toy model and byte tokenizer consumable by the regular TRACE runner."""
    specials = ["<pad>", "<bos>", "<eos>", "<unk>"]
    vocab = {
        token: i for i, token in enumerate(specials + sorted(pre_tokenizers.ByteLevel.alphabet()))
    }
    tok = Tokenizer(models.BPE(vocab, [], unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    config = {
        "vocab_size": len(vocab),
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "head_dim": 8,
        "max_position_embeddings": 8192,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        if family == "llama31":
            rope = {
                "rope_type": "llama3",
                "rope_theta": 500000.0,
                "factor": 8.0,
                "original_max_position_embeddings": 1024,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
            }
            base = LlamaForCausalLM(LlamaConfig(**config, rope_parameters=rope))
        elif family == "gemma2":
            base = Gemma2ForCausalLM(
                Gemma2Config(**config, sliding_window=32, query_pre_attn_scalar=8)
            )
        else:
            raise ValueError(family)
    base.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


class TinyModelTests(TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(123)

    def test_llama31(self):
        self.check_family("llama31")

    def test_gemma2(self):
        self.check_family("gemma2")

    def check_family(self, family):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = str(tiny_checkpoint(folder / "base", family))
        engine = load(family, path, None, "cpu")
        engine.target_limit = 5
        row = {"prompt": "Which?\n\nChoices:\nA. One\nB. Two\n\nAnswer:", "answer": "B\n2"}
        source = engine.source(row["prompt"])
        ids, labels = engine.example(row)
        target = engine.tokens(row["answer"]) + [engine.tokenizer.eos_token_id]
        self.assertEqual(ids.tolist(), [source + target])
        self.assertEqual(labels.tolist(), [[-100] * len(source) + target])
        with torch.no_grad():
            forward = engine.model(input_ids=ids, labels=labels, use_cache=False)
        # A token predicting the first answer is at the final prompt position.
        expected = torch.nn.functional.cross_entropy(
            forward.logits[0, len(source) - 1 : -1].float(), labels[0, len(source) :]
        )
        torch.testing.assert_close(forward.loss, expected)
        scores = forward.logits[0, len(source) - 1]
        letter = max("AB", key=lambda char: scores[engine.tokens(char)[0]].item())
        self.assertEqual(engine.choose(source, "AB"), letter)
        prediction = engine.predict("ScienceQA", row["prompt"], constrained=True)
        self.assertTrue(prediction.startswith(letter + "\n"))
        for task in ("C-STANCE", "FOMC"):
            self.assertIn(engine.predict(task, "?", constrained=True), tuple("ABC"))

        with self.assertRaises(ValueError):
            engine.complete(source, engine.context)
        self.assertIsInstance(engine.complete(source, 2, sample=True), str)
        original = {k: p.detach().clone() for k, p in engine.model.named_parameters()}
        stats = engine.train_stage(
            [row, {"prompt": "2+2?", "answer": "4"}, row],
            seed=3,
            epochs=1,
            batch_size=2,
            lr=0.01,
        )
        self.assertTrue(math.isfinite(stats["loss"]))
        self.assertEqual(stats["updates"], 2)  # includes the short final batch
        self.assertEqual(stats["tokens"], 2 * len(target) + 2)
        updated = {k for k, p in engine.model.named_parameters() if not torch.equal(p, original[k])}
        self.assertTrue(updated)
        self.assertTrue(all("lora_" in k for k in updated))

        with torch.no_grad():
            trained = engine.model(input_ids=ids, use_cache=False).logits
            self.assertFalse(torch.equal(trained, forward.logits))
            with engine.model.disable_adapter():
                base = engine.model(input_ids=ids, use_cache=False).logits
                self.assertIsInstance(engine.complete(source, 3, sample=True), str)
                torch.testing.assert_close(base, forward.logits)
            torch.testing.assert_close(engine.model(input_ids=ids, use_cache=False).logits, trained)
        adapter = folder / "adapter"
        engine.model.save_pretrained(adapter)
        restored = load(family, path, None, "cpu", adapter=str(adapter))
        with torch.no_grad():
            torch.testing.assert_close(
                restored.model(input_ids=ids, use_cache=False).logits, trained
            )
