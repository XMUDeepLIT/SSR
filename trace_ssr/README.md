# Self-Synthesized Rehearsal on TRACE

This standalone runner adapts [SSR](https://aclanthology.org/2024.acl-long.77/) to the eight sequential tasks of [TRACE](https://arxiv.org/abs/2310.06762). The existing SuperNI and Alpaca scripts and their dependency pins stay unchanged.

## Prepare and check

Run from the repository root in a separate Python 3.11+ environment. Install a PyTorch build suitable for the target device.

```bash
python -m venv .venv-trace
source .venv-trace/bin/activate
python -m pip install -r requirements-trace.txt

# Fetch the authors' archive and extract only the 24 files for this size.
python -m trace_ssr.data
python -m trace_ssr.data --verify
python -m trace_ssr.run --family llama31
python -m trace_ssr.run --family gemma2
```

The two runner commands verify the data and print the full schedule without downloading weights, starting training or writing checkpoints. For the smaller variant, keep the files separate.

```bash
python -m trace_ssr.data --size 500 --root .cache/trace500
python -m trace_ssr.run --family gemma2 --size 500 --data .cache/trace500
```

If the automatic download is unavailable, obtain the ZIP from the [TRACE release](https://github.com/BeyonderXX/TRACE/blob/462e39f616134f4f819efeb3baea8638c03c7db4/README.md) and pass `--archive /path/to/TRACE-Benchmark.zip` to the data command. The preparation step checks the archive and each extracted file against SHA-256 manifests. Existing different files are rejected. Only the manifests are distributed here.

| Release | Training rows | Evaluation rows | Test rows |
|---|---:|---:|---:|
| TRACE-5000 | 40,000 | 7,588 | 7,794 |
| TRACE-500 | 4,000 | 741 | 781 |

The loader preserves repetitions, formatting, rationales and the authors' split membership. **Avoid tuning on FOMC eval.** All 496 FOMC eval pairs in TRACE-5000 also occur in its test split. TRACE-500 also has partial overlap. Some tasks have duplicate training rows and train/test overlap in the release. The runner performs no model selection on evaluation scores.

## Training protocol

The [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B) and [Gemma 2 9B](https://huggingface.co/google/gemma-2-9b) presets use pinned **base** checkpoints and raw TRACE prompts. Obtain the relevant model access and authenticate with Hugging Face before a real run. Use `--model-path` for another compatible checkpoint of that family, e.g. a local Gemma 2 2B base model. Pin custom repositories with `--revision` and `--encoder-revision`. Keep local checkpoint directories immutable across restarts.

Full training requires a BF16-capable CUDA GPU, an explicit `--execute` and a dedicated output directory. Each line below starts a separate full study when invoked.

```bash
python -m trace_ssr.run --family llama31 --output trace-runs/llama31 --execute
python -m trace_ssr.run --family gemma2 --output trace-runs/gemma2 --execute
```

1. Train a single continuing rank-8 LoRA on the current split plus the stored synthetic pairs from each earlier stage. The first stage has no replay. The adapter persists while AdamW and the cosine schedule restart at each task. Only answer tokens and EOS contribute to the causal loss.
2. Before leaving a task, disable LoRA to sample new inputs from the frozen base with two in-context examples drawn from a fixed 1% demonstration pool of that task's training rows. Use temperature 0.9, top-p 0.6 and repetition penalty 1.2. Reconstruct the original task prompt around each parsed input. Exclude copied demonstrations, duplicates and malformed pairs. Only the selected prompts survive. No next-task rehearsal is needed after task eight.
3. Following the repository's [input selection](../custom/icl_gen/kmeans_self.py), cluster normalized [SimCSE](https://huggingface.co/princeton-nlp/sup-simcse-roberta-base) input representations into up to 20 groups. Select central inputs proportionally, rounding quotas to preserve the requested total. The TRACE adaptation oversamples two candidates per retained pair and bounds generation retries. Insufficient valid candidates raise an error. `--selection random` is a separate ablation.
4. Discard the sampled answers and [refine](../custom/icl_gen/label_param.py) the selected inputs with the latest adapter using greedy decoding. Save the pairs once for all future stages. Empty refinements are retried with fresh synthetic inputs from the same demonstration pool.

The default memory is 10% **per completed task**, following the SuperNI SSR ratio. With TRACE-5000 this contributes 500 pairs per earlier task, growing to 3,500 alongside 5,000 current rows at stage eight. Set `--memory` to change the number per earlier task. The method uses real examples as demonstrations while learning each task. The rehearsal memory contains synthetic text.

The LoRA settings follow the [SSR continual script](../src/scripts-ni-c012/lora/cl/llama2-7b-chat/llama2-7b-chat.lora.cl_queue_iclgen_self.3ep.bs32x1x1.lr2e-04.bf16.sh). Defaults are Q/V projections, alpha 32, dropout 0.1, learning rate 0.0002, three epochs, effective batch 32 via gradient accumulation, gradient clipping at 1 and seed 42. The runner keeps the beginning and end of prompts longer than 1,024 tokens and reserves up to 512 tokens for answers. Long meeting and code demonstrations use excerpts. These choices adapt the original pipeline to TRACE and can remove relevant context.

## Evaluation and recovery

The [TRACE LoRA order](https://github.com/BeyonderXX/TRACE/blob/462e39f616134f4f819efeb3baea8638c03c7db4/scripts/train_lora.sh) is fixed. Each stage evaluates all tasks seen so far, for 36 cells. The default split is test. Use a separate output directory for `--split eval`.

| Task | Primary metric |
|---|---|
| C-STANCE | Exact stance letter |
| FOMC | Exact stance letter |
| MeetingBank | ROUGE-L F1 |
| Py150 | Code similarity using the pure-Python FuzzyWuzzy ratio convention |
| ScienceQA | First answer letter, followed by a generated explanation |
| NumGLUE-cm | Exact short answer, including nonnumeric answers |
| NumGLUE-ds | Exact short answer |
| 20Minuten | Single-reference SARI with the raw source prompt |

The default SSR path uses unconstrained greedy generation, which can produce invalid labels. Two independent options expose classification ablations. `--constrain-refinement` ranks valid letters by mean token log probability when constructing synthetic targets. `--constrain-evaluation` changes the evaluation decoder separately. C-STANCE and FOMC use A/B/C. ScienceQA uses the choices present in each question and still generates a rationale. Report the decoding settings with results.

Each stage stores a LoRA checkpoint, training statistics, synthetic pairs where applicable, predictions and scores. Add `--resume` to the original training command to recover the latest saved fit and reuse completed evaluation files. A fit interrupted before checkpointing restarts that task. The runner rejects a different plan or training source. Keep a single writer per output directory.

`report.json` contains the lower-triangular score matrix, overall performance (OP), and backward transfer in percentage points. BWT averages changes on the previous t−1 tasks as in the published TRACE tables. BWT_eq3 also reports the printed Equation 3 convention with denominator t. Both report zero at the first task. The separate general-ability, instruction-following and safety evaluations are outside this task stream.

## Offline smoke tests

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -p 'test_trace*.py' -v
```

The tests use miniature randomly initialized Llama and Gemma 2 models, a local tokenizer, a tiny RoBERTa encoder and invented rows. The sequence test supplies formatted ICL continuations to exercise parsing, selection and recovery, while separate tests call real sampling on both architectures. These checks cover mechanics only. They do not measure the quality of pretrained synthesis or benchmark performance.
