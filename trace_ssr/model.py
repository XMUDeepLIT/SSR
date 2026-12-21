"""One persistent language LoRA. Disable it for base ICL, enable it for refinement."""

import math
import random

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import MODELS
from .synthesis import science_choices


def load(family, model_path, revision, device, adapter=None):
    """Use a base checkpoint and the raw TRACE prompts, without a chat template."""
    name, expected = MODELS[family]
    path = model_path or name
    tokenizer = AutoTokenizer.from_pretrained(path, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        revision=revision,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    )
    if model.config.model_type != expected:
        raise ValueError(f"{family} requires a {expected} checkpoint")
    return CausalSSR(model.to(device), tokenizer, adapter)


class CausalSSR:
    def __init__(self, base, tokenizer, adapter=None, *, source_limit=1024, target_limit=512):
        if tokenizer.eos_token_id is None or min(source_limit, target_limit) < 2:
            raise ValueError("An EOS token and space for both prompt and answer are required")
        self.tokenizer = tokenizer
        self.source_limit, self.target_limit = source_limit, target_limit
        self.context = base.config.max_position_embeddings
        if source_limit + target_limit > self.context:
            raise ValueError("Prompt and answer limits exceed the model context")
        if adapter is None:
            config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=8,
                lora_alpha=32,
                lora_dropout=0.1,
                target_modules=["q_proj", "v_proj"],
            )
            self.model = get_peft_model(base, config)
        else:
            self.model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
        self.model.eval()
        self.device = self.model.device
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        if not self.params or any(
            "lora_" not in k for k, p in self.model.named_parameters() if p.requires_grad
        ):
            raise ValueError("Expected only trainable LoRA factors")

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def source(self, prompt, *, icl=False):
        ids = self.tokens(prompt)
        bos = self.tokenizer.bos_token_id
        if bos is not None and ids[:1] != [bos]:
            ids.insert(0, bos)
        if not ids:
            raise ValueError("Empty prompt")
        if not icl and len(ids) > self.source_limit:
            # Keep the task instruction and the final question / completion cursor.
            head = self.source_limit // 4
            ids = ids[:head] + ids[-(self.source_limit - head) :]
        return ids

    def tensor(self, ids):
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def example(self, row):
        source = self.source(row["prompt"])
        answer = self.tokens(row["answer"])[: self.target_limit - 1]
        if not answer:
            raise ValueError("Empty target")
        answer.append(self.tokenizer.eos_token_id)
        return self.tensor(source + answer), self.tensor([-100] * len(source) + answer)

    @torch.no_grad()
    def complete(self, ids, budget, *, sample=False):
        """Decode only new tokens. The input may include a forced answer prefix."""
        if budget < 1 or len(ids) + budget > self.context:
            raise ValueError("Completion would exceed the context window")
        self.model.eval()
        inputs = self.tensor(ids)
        pad = self.tokenizer.pad_token_id
        kwargs = {"top_p": 0.6, "temperature": 0.9, "repetition_penalty": 1.2} if sample else {}
        output = self.model.generate(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            use_cache=True,
            do_sample=sample,
            max_new_tokens=budget,
            num_beams=1,
            pad_token_id=self.tokenizer.eos_token_id if pad is None else pad,
            **kwargs,
        )
        return self.tokenizer.decode(
            output[0, len(ids) :],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    @torch.no_grad()
    def choose(self, ids, choices):
        """Optional ablation. Rank each complete answer letter, including multi-token labels."""

        def likelihood(label):
            tokens = self.tokens(label)
            if not tokens:
                raise ValueError("Empty class tokenization")
            x = self.tensor(ids + tokens)
            logits = self.model(input_ids=x, use_cache=False, logits_to_keep=len(tokens) + 1).logits
            return -torch.nn.functional.cross_entropy(
                logits[0, -len(tokens) - 1 : -1].float(),
                x[0, -len(tokens) :],
            ).item()

        self.model.eval()
        return max(choices, key=likelihood)

    def predict(self, task, prompt, constrained=False):
        ids = self.source(prompt)
        if constrained and task in ("C-STANCE", "FOMC"):
            return self.choose(ids, "ABC")
        if constrained and task == "ScienceQA":
            letter = self.choose(ids, science_choices(prompt))
            prefix = self.tokens(letter + "\n")
            return letter + "\n" + self.complete(ids + prefix, self.target_limit - len(prefix))
        return self.complete(ids, self.target_limit)

    def train_stage(self, rows, *, seed, epochs, batch_size, lr):
        """Token-mean causal SFT on a shuffled union of real and synthetic rows."""
        if not rows or min(batch_size, epochs, lr) <= 0:
            raise ValueError("Invalid training schedule")
        self.model.train()
        order = list(range(len(rows)))
        rng = random.Random(seed)
        steps = math.ceil(len(rows) / batch_size) * epochs
        optimizer = torch.optim.AdamW(self.params, lr=lr, weight_decay=0)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
        updates = tokens = 0
        total = torch.zeros((), device=self.device)
        for _ in range(epochs):
            rng.shuffle(order)
            for start in range(0, len(rows), batch_size):
                # Accumulating one row at a time avoids padding and fits long TRACE sequences.
                group = [self.example(rows[i]) for i in order[start : start + batch_size]]
                sizes = [int(y.ne(-100).sum()) for _, y in group]
                denominator = sum(sizes)
                optimizer.zero_grad(set_to_none=True)
                for (x, y), size in zip(group, sizes):
                    loss = self.model(input_ids=x, labels=y, use_cache=False).loss
                    (loss * (size / denominator)).backward()
                    total += loss.detach().float() * size
                torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
                updates += 1
                tokens += denominator
                if updates % 25 == 0:
                    print(
                        f"Update {updates}/{steps}, token CE {total.item() / tokens:.4f}",
                        flush=True,
                    )
        optimizer.zero_grad(set_to_none=True)
        self.model.eval()
        return {"updates": updates, "tokens": tokens, "loss": total.item() / tokens}
