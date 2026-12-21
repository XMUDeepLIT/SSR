"""Plan a TRACE sequence by default. Only --execute loads weights or trains."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import ENCODER, MODELS, REVISIONS
from .data import TASKS, verify
from .metrics import score, summary


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--family", choices=list(MODELS), required=True)
    p.add_argument("--model-path", help="Local base checkpoint or HF repository override")
    p.add_argument("--revision", help="Pin an HF model revision for a study")
    p.add_argument("--size", type=int, choices=[500, 5000], default=5000)
    p.add_argument("--data", type=Path, default=Path(".cache/trace"))
    p.add_argument("--output", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32, help="Effective batch via accumulation")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--memory", type=int, help="Synthetic pairs per earlier task (default 10%%)")
    p.add_argument("--selection", choices=["kmeans", "random"], default="kmeans")
    p.add_argument("--encoder", default=ENCODER)
    p.add_argument("--encoder-revision", help="Pin an alternative SimCSE checkpoint revision")
    p.add_argument(
        "--constrain-refinement",
        action="store_true",
        help="Ablation: rank valid class letters during refinement only",
    )
    p.add_argument(
        "--constrain-evaluation",
        action="store_true",
        help="Separate diagnostic: rank valid letters at evaluation",
    )
    p.add_argument("--split", choices=["eval", "test"], default="test")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--execute", action="store_true", help="Enable full single-GPU training")
    a = p.parse_args(argv)
    a.model_path = a.model_path or MODELS[a.family][0]
    a.revision = a.revision or REVISIONS.get(a.model_path)
    a.encoder_revision = a.encoder_revision or REVISIONS.get(a.encoder)
    if a.memory is None:
        a.memory = a.size // 10
    if not (
        0 <= a.seed < 2**32
        and 1 <= a.memory <= a.size
        and min(a.epochs, a.batch_size) >= 1
        and 0 < a.lr < float("inf")
    ):
        p.error("Invalid seed, memory or optimization settings")
    if a.execute and not a.output:
        p.error("--execute requires a dedicated --output directory")
    return a


def plan(a):
    counts = verify(a.data, size=a.size)
    stages = []
    for i, task in enumerate(TASKS):
        stages.append(
            {
                "task": task,
                "real": counts[task]["train"],
                "replay": a.memory * i,
                "evaluate": {t: counts[t][a.split] for t in TASKS[: i + 1]},
            }
        )
    settings = {
        k: v for k, v in vars(a).items() if k not in ("data", "output", "resume", "execute")
    }
    return {
        "settings": settings,
        "stages": stages,
        "code": hashlib.sha256(
            b"".join(
                p.name.encode() + p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py"))
            )
        ).hexdigest(),
    }


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def rehearsal(engine, task, rows, cfg, seed, encoder):
    """Select base-model inputs, then refine once using the latest active adapter."""
    from .synthesis import synthesize

    budget = min(1024, engine.context // 2)
    pairs = {}
    for _ in range(3):
        engine.model.eval()
        with engine.model.disable_adapter():
            prompts = synthesize(
                task,
                rows,
                lambda icl: engine.complete(engine.source(icl, icl=True), budget, sample=True),
                count=cfg.memory - len(pairs),
                seed=seed,
                encode=encoder,
                fits=lambda icl: len(engine.source(icl, icl=True)) + budget <= engine.context,
            )
        for prompt in prompts:
            if prompt not in pairs:
                answer = engine.predict(task, prompt, cfg.constrain_refinement).strip()
                if answer:
                    pairs[prompt] = answer
        if len(pairs) == cfg.memory:
            return [{"prompt": p, "answer": a} for p, a in pairs.items()]
    raise RuntimeError(f"{task}: only {len(pairs)}/{cfg.memory} nonempty refined answers")


def evaluate(engine, task, rows, cfg, path):
    """Pass only the question at prediction time. Keep original answer whitespace."""
    if path.exists():
        predictions = read(path)
    else:
        predictions = [
            engine.predict(task, row["prompt"], cfg.constrain_evaluation) for row in rows
        ]
        write(path, predictions)
    return score(
        task,
        predictions,
        [row["answer"] for row in rows],
        sources=[row["prompt"] for row in rows],
    )


def run(cfg, spec, device="cuda"):
    """Keep a single adapter across stages, restoring the latest saved fit on resume."""
    import torch

    from .data import iter_rows
    from .model import load
    from .synthesis import SimCSE

    out = cfg.output
    manifest = out / "plan.json"
    if manifest.exists():
        if not cfg.resume or read(manifest) != spec:
            raise ValueError("Existing output requires --resume and an identical plan")
    else:
        out.mkdir(exist_ok=True, parents=True)
        if any(out.iterdir()):
            raise ValueError("Refusing to overwrite an unrelated directory")
        write(manifest, spec)

    engine = encoder = None
    memory, matrix = [], []
    previous = None
    for i, stage in enumerate(spec["stages"]):
        task = stage["task"]
        folder = out / f"{i + 1:02d}-{task}"
        fit, result = folder / "fit", folder / "result.json"
        replay = folder / "synthetic.json"
        folder.mkdir(exist_ok=True)
        if len(memory) != stage["replay"]:
            raise ValueError("Replay budget changed")
        if not result.exists():
            seed = cfg.seed + i * 10
            torch.manual_seed(seed)
            if engine is None:
                adapter = fit / "adapter" if fit.exists() else previous
                engine = load(cfg.family, cfg.model_path, cfg.revision, device, adapter=adapter)
            rows = list(iter_rows(cfg.data, task, "train"))
            if len(rows) != stage["real"]:
                raise ValueError("Training split changed")
            if not fit.exists():
                print(f"{task}: {len(rows)} current + {len(memory)} synthetic", flush=True)
                torch.manual_seed(seed + 1)
                stats = engine.train_stage(
                    rows + memory,
                    seed=seed,
                    epochs=cfg.epochs,
                    batch_size=cfg.batch_size,
                    lr=cfg.lr,
                )
                with TemporaryDirectory(dir=folder) as temp:
                    pending = Path(temp) / "fit"
                    engine.model.save_pretrained(pending / "adapter", save_embedding_layers=False)
                    write(pending / "train.json", stats)
                    pending.rename(fit)
            if i + 1 < len(spec["stages"]) and not replay.exists():
                if cfg.selection == "kmeans" and encoder is None:
                    encoder = SimCSE(
                        device=device,
                        model_name=cfg.encoder,
                        revision=cfg.encoder_revision,
                    )
                torch.manual_seed(seed + 2)
                print(
                    f"{task}: synthesizing {cfg.memory} pairs for future stages",
                    flush=True,
                )
                write(replay, rehearsal(engine, task, rows, cfg, seed + 2, encoder))
            scores = {}
            for name, count in stage["evaluate"].items():
                test = list(iter_rows(cfg.data, name, cfg.split))
                if len(test) != count:
                    raise ValueError("Evaluation split changed")
                scores[name] = evaluate(
                    engine, name, test, cfg, folder / f"{name}.predictions.json"
                )
            write(result, {"task": task, "scores": scores, "train": read(fit / "train.json")})
        saved = read(result)
        if saved["task"] != task or set(saved["scores"]) != set(stage["evaluate"]):
            raise ValueError("Incomplete stage result")
        matrix.append([saved["scores"][name]["score"] for name in stage["evaluate"]])
        previous = fit / "adapter"
        if not (previous / "adapter_model.safetensors").is_file():
            raise ValueError("Missing LoRA checkpoint")
        if i + 1 < len(spec["stages"]):
            new = read(replay)
            if (
                len(new) != cfg.memory
                or len({r["prompt"] for r in new}) != cfg.memory
                or any(not r["answer"].strip() for r in new)
            ):
                raise ValueError("Invalid synthetic memory")
            memory.extend(new)
        print(task, summary(matrix), flush=True)
    report = dict(
        tasks=[s["task"] for s in spec["stages"]],
        matrix=matrix,
        settings=spec["settings"],
        **summary(matrix),
    )
    write(out / "report.json", report)
    return report


def main(argv=None):
    cfg = arguments(argv)
    spec = plan(cfg)
    print(json.dumps(spec, indent=2))
    if cfg.execute:
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("The full run requires a BF16-capable CUDA GPU")
        run(cfg, spec)
    else:
        print("Plan only. No weights loaded and no training started.")


if __name__ == "__main__":
    main()
