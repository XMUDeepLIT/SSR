"""Primary scores for TRACE's eight sequential tasks, in percentage points.

See Table 4 of https://arxiv.org/abs/2310.06762 and the released evaluators at
https://github.com/BeyonderXX/TRACE/tree/462e39f616134f4f819efeb3baea8638c03c7db4/evaluations
"""

import re
from collections import Counter
from difflib import SequenceMatcher
from statistics import fmean

from .data import TASKS


def _code(text):
    """Expand named literals and canonicalize unnamed placeholders in Py150."""
    text = text.replace("<NUM_LIT>", "0").replace("<STR_LIT>", "").replace("<CHAR_LIT>", "")
    return re.sub(r"<(?:NUM|STR|CHAR)_LIT:(.*?)>", r"\1", text, flags=re.DOTALL)


def _similarity(prediction, reference):
    # FuzzyWuzzy 0.18's default pure-Python ratio, independent of optional
    # Levenshtein installations. TRACE rounds per line before averaging.
    a, b = _code(prediction), _code(reference)
    return round(100 * SequenceMatcher(None, a, b).ratio()) if a and b else 0


def _ratio(num, denom):
    return num / denom if denom else 1.0


def _f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision and recall else 0.0


def _sari_components(source, prediction, reference):
    """Single-reference keep F1, deletion precision and addition F1 for one order."""
    kept = source & prediction
    expected = source & reference
    kept_precision = _ratio(sum(min(1, reference[g] / kept[g]) for g in kept), len(kept))
    kept_recall = _ratio(sum((kept & reference).values()), sum(expected.values()))

    deleted = source - prediction
    delete_precision = _ratio(
        sum(max(0, 1 - reference[g] / deleted[g]) for g in deleted), len(deleted)
    )

    added = prediction.keys() - source.keys()
    wanted = reference.keys() - source.keys()
    correct = len(added & wanted)
    return (
        _f1(kept_precision, kept_recall),
        delete_precision,
        _f1(_ratio(correct, len(added)), _ratio(correct, len(wanted))),
    )


def _sari(source, prediction, reference, tokenize):
    # Hugging Face datasets 2.13.1 SARI conventions, including 0/0 = 1.
    # Use the original prompt, as in TRACE's data collator, without chat wrapping.
    texts = [tokenize(text.lower()).split(" ") for text in (source, prediction, reference)]
    components = []
    for order in range(1, 5):
        counts = [Counter(zip(*(words[i:] for i in range(order)))) for words in texts]
        components.extend(_sari_components(*counts))
    return fmean(components)


def score(
    task: str,
    predictions: list[str],
    references: list[str],
    sources: list[str] | None = None,
) -> dict[str, float]:
    """Score rows in release order. 20Minuten also requires the raw TRACE prompts."""
    if task not in TASKS:
        raise ValueError(f"Unknown TRACE task {task}")
    if not predictions or len(predictions) != len(references):
        raise ValueError("Provide one prediction per reference and at least one row")
    for group in (predictions, references, sources if sources is not None else []):
        if isinstance(group, str) or any(not isinstance(s, str) for s in group):
            raise TypeError("Expected sequences of text")
    if any(not target.strip() for target in references):
        raise ValueError("Empty reference")
    if sources is not None and len(sources) != len(predictions):
        raise ValueError("Source and prediction counts differ")

    pairs = zip(predictions, references)
    if task == "20Minuten":
        if sources is None or any(not s.strip() for s in sources):
            raise ValueError("20Minuten SARI requires the original source prompts")
        from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a

        tokenize = Tokenizer13a()
        name = "sari"
        value = 100 * fmean(
            _sari(s, p, r, tokenize) for s, p, r in zip(sources, predictions, references)
        )
    elif task == "MeetingBank":
        from rouge import Rouge

        rouge = Rouge(metrics=["rouge-l"])
        # TRACE passes the reference first. Keep empty generations in the denominator.
        name = "rouge-L"
        value = 100 * fmean(
            rouge.get_scores(r, p, avg=True)["rouge-l"]["f"]
            if p.replace(".", "").strip() and r.replace(".", "").strip()
            else 0
            for p, r in pairs
        )
    elif task == "Py150":
        name = "similarity"
        value = fmean(_similarity(p, r) for p, r in pairs)
    elif task == "ScienceQA":
        # Answer letter followed by a rationale. An empty prediction is incorrect.
        name = "accuracy"
        value = 100 * fmean(p[:1] == r[:1] for p, r in pairs)
    else:
        # C-STANCE and FOMC labels, and NumGLUE's free-form short answers.
        # NumGLUE-cm includes words as well as numbers. No substring matching.
        name = "accuracy"
        value = 100 * fmean(p == r for p, r in pairs)
    return {"score": value, name: value}


def summary(matrix: list[list[float]]) -> dict[str, float]:
    """Summarize a seen-task triangle, with all entries in percentage points.

    Row k contains the scores on tasks 0..k immediately after learning task k.
    BWT uses the t−1 previous tasks, matching TRACE Appendix Tables 7–11.
    BWT_eq3 uses t as the denominator, as printed in the paper's Equation 3.
    At the first stage there are no previous tasks, so we report zero transfer.
    """
    if not 1 <= len(matrix) <= len(TASKS):
        raise ValueError("Expected one to eight stages")
    for i, row in enumerate(matrix, 1):
        if len(row) != i or any(not 0 <= value <= 100 for value in row):
            raise ValueError(f"Expected {i} scores in [0, 100] for stage {i}")
    final = matrix[-1]
    changes = [value - matrix[i][i] for i, value in enumerate(final[:-1])]
    return {
        "OP": fmean(final),
        "BWT": fmean(changes) if changes else 0.0,
        "BWT_eq3": sum(changes) / len(final),
    }
