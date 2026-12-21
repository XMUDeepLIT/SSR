"""Generate TRACE inputs with SSR's base-model ICL and input-only selection.

The label in a sampled pair is disposable. The caller refines each selected
prompt with the latest task checkpoint, as in custom/icl_gen/label_param.py.
"""

import math
import random
import re

import numpy as np

from . import ENCODER

# Delimit the variable part of an *original* TRACE prompt. Keep the release's
# instructions, including fixed label choices, when rebuilding a synthetic one.
_FRAMES = {
    "C-STANCE": ("\n文本：\n", "\n态度："),
    "FOMC": ("\nText:\n", "\nStance:"),
    "MeetingBank": ("\nMeeting transcripts:\n", "\nSummary:"),
    "Py150": ("<s> ", " <EOL>"),
    "ScienceQA": ("\n\nQuestion:\n", "\n\nAnswer:"),
    "NumGLUE-cm": ("\nQuestion:\n", "\nAnswer:"),
    "NumGLUE-ds": ("\nQuestion:\n", "\nAnswer:"),
    "20Minuten": ("\n\nParagraph:\n", "\n\nSimplification:"),
}


def science_choices(prompt: str) -> tuple[str, ...]:
    """Get this question's valid letters. Some TRACE options span multiple lines."""
    question, sep, options = prompt.partition("\n\nChoices:\n")
    options = options.removesuffix("\n\nAnswer:")
    parts = re.split(r"(?m)^([A-Z])\. ", options)
    letters = tuple(parts[1::2])
    if (
        not sep
        or not question.split("\n\nQuestion:\n")[-1].strip()
        or parts[0].strip()
        or not 2 <= len(letters) <= 4
        or letters != tuple("ABCD"[: len(letters)])
        or not all(text.strip() for text in parts[2::2])
    ):
        raise ValueError("Expected consecutive ScienceQA choices starting at A")
    return letters


class SimCSE:
    """Batched pooled embeddings following custom/niv2-c012/text2emb.py."""

    def __init__(self, device="cpu", model_name=ENCODER, revision=None):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.model = AutoModel.from_pretrained(model_name, revision=revision).to(device).eval()
        self.device = device

    def __call__(self, texts):
        import torch

        vectors = []
        with torch.inference_mode():
            for i in range(0, len(texts), 32):
                inputs = self.tokenizer(
                    texts[i : i + 32],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                outputs = self.model(**inputs.to(self.device))
                vectors.append(outputs.pooler_output.float().cpu().numpy())
        return np.concatenate(vectors)


def _representatives(vectors, count, clusters, seed):
    """K-means++ on normalized inputs, then nearest-to-centroid per cluster."""
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite embedding matrix")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not (norms > 0).all():
        raise ValueError("Empty embedding in SSR selection")
    x = x / norms
    rng = np.random.default_rng(seed)
    centers = [x[rng.integers(len(x))]]
    nearest = np.full(len(x), np.inf)
    for _ in range(1, min(clusters, len(x))):
        nearest = np.minimum(nearest, ((x - centers[-1]) ** 2).sum(axis=1))
        if not nearest.any():  # Fewer distinct vectors than requested clusters.
            break
        centers.append(x[rng.choice(len(x), p=nearest / nearest.sum())])
    centers = np.stack(centers)
    labels = None
    for _ in range(100):
        distances = (centers**2).sum(axis=1) - 2 * x @ centers.T
        new = distances.argmin(axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for group in np.unique(labels):
            centers[group] = x[labels == group].mean(axis=0)

    # Largest remainders preserve the requested total even for small pools.
    sizes = np.bincount(labels, minlength=len(centers))
    quotas, remainder = np.divmod(count * sizes, len(x))
    quotas[np.argsort(-remainder, kind="stable")[: count - quotas.sum()]] += 1
    distances = ((x - centers[labels]) ** 2).sum(axis=1)
    selected = []
    for group, quota in enumerate(quotas):
        indices = np.flatnonzero(labels == group)
        selected.extend(indices[np.argsort(distances[indices], kind="stable")[:quota]])
    return selected


def _key(text):
    return " ".join(text.split()).casefold()


def _examples(task, rows, limit, rng):
    """Sample a single demonstration pool, avoiding repeated TRACE training rows."""
    marker, suffix = _FRAMES[task]
    first = rows[0]["prompt"]
    definition, sep, _ = first.partition(marker)
    if not sep:
        raise ValueError(f"Missing {task} input marker")
    prefix = definition + marker
    demos = {}
    for i in rng.sample(range(len(rows)), len(rows)):
        row = rows[i]
        prompt = row["prompt"]
        if not prompt.startswith(prefix) or not prompt.endswith(suffix):
            raise ValueError(f"Unexpected {task} training prompt")
        body = prompt[len(prefix) : -len(suffix)].strip()
        if body:
            demos.setdefault(_key(body), (body, row["answer"].strip()))
        if len(demos) == limit:
            break
    if len(demos) < limit:
        raise ValueError(f"{task} has fewer than {limit} distinct demonstration inputs")
    return prefix, suffix, list(demos.values())


def _pack(task, prefix, demos, fits):
    # TRACE transcripts can exceed 300k characters. Shorten demo excerpts only,
    # retaining the cursor end of Py150 and all choices in classification tasks.
    instruction = prefix.split(_FRAMES[task][0])[0] or "Complete the next line of Python."
    for cap in (2048, 1024, 512, 256, 128):
        shown = []
        pairs = []
        for body, answer in demos:
            if task == "Py150":
                body = body[-cap:]
            elif task in ("MeetingBank", "20Minuten"):
                body = body[:cap]
            shown.append(body)
            pairs.append(f"Input: {body}\nOutput: {answer[: cap // 2]}")
        prompt = "\n\n".join([instruction, *pairs, "Input:"])
        if fits is None or fits(prompt):
            return prompt, shown
    return None


def _parse(task, text, prefix, suffix):
    # Accept several pairs per continuation. Only complete pairs can be used:
    # in particular a truncated final question may be missing some choices.
    for block in re.split(r"(?m)^[ \t]*Input:", text):
        pair = re.split(r"(?m)^[ \t]*Output:", block)
        if len(pair) != 2 or not pair[1].strip():
            continue
        body = pair[0].strip().removeprefix(prefix).removesuffix(suffix).strip()
        if not body or (task != "Py150" and suffix.strip() in body):
            continue
        if task == "C-STANCE":
            fields = body.split("\n对象：\n")
            if len(fields) != 2 or not all(part.strip() for part in fields):
                continue
        if task == "ScienceQA":
            try:
                science_choices(body)
            except ValueError:
                continue
        yield body


def synthesize(
    task,
    rows,
    generate,
    *,
    count,
    seed,
    shots=2,
    pool_size=None,
    demo_count=None,
    encode=None,
    clusters=20,
    max_attempts=None,
    fits=None,
) -> list[str]:
    """Select exactly count new prompts from current-task training examples.

    generate(icl_prompt) returns only the sampled base-model continuation.
    Use fits(icl_prompt) to reserve room for generation in the model's context.
    encode(list_of_input_bodies) returns an embedding matrix for k-means.
    Passing None requests the SSR random-selection ablation. Sampling the
    demonstration subset and selecting representatives use local seeded RNGs.
    """
    if count < 0 or shots < 1 or clusters < 1 or task not in _FRAMES:
        raise ValueError("Invalid TRACE task or synthesis parameters")
    if not count:
        return []
    rows = list(rows)
    if demo_count is None:
        demo_count = max(shots, math.ceil(len(rows) * 0.01))
    if pool_size is None:
        pool_size = 2 * count
    if max_attempts is None:
        max_attempts = 8 * pool_size
    if not shots <= demo_count <= len(rows) or pool_size < count or max_attempts < 1:
        raise ValueError("Invalid demo, pool or retry budget")
    rng = random.Random(seed)
    prefix, suffix, demos = _examples(task, rows, demo_count, rng)
    used = {_key(body) for body, _ in demos}
    pool = []
    for _ in range(max_attempts):
        packed = _pack(task, prefix, rng.sample(demos, shots), fits)
        if packed is None:
            continue
        prompt, shown = packed
        used.update(map(_key, shown))
        for body in _parse(task, generate(prompt), prefix, suffix):
            key = _key(body)
            if key not in used:
                used.add(key)
                pool.append(body)
            if len(pool) == pool_size:
                break
        if len(pool) == pool_size:
            break
    if len(pool) != pool_size:
        raise RuntimeError(
            f"{task}: obtained {len(pool)}/{pool_size} distinct inputs "
            f"in {max_attempts} attempts. Check ICL context and pair format."
        )
    if encode is None:
        selected = rng.sample(range(len(pool)), count)
    else:
        vectors = encode(pool)
        if len(vectors) != len(pool):
            raise ValueError("Expected one embedding per synthetic input")
        selected = _representatives(vectors, count, clusters, seed)
    return [prefix + pool[i] + suffix for i in selected]
