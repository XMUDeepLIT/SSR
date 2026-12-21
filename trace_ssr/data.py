"""Prepare the authors' eight-task TRACE splits. Use separate roots for each size.

python -m trace_ssr.data --root .cache/trace
python -m trace_ssr.data --size 500 --root .cache/trace500
python -m trace_ssr.data --size 500 --root .cache/trace500 --verify
"""

import argparse
import hashlib
import json
import shutil
import ssl
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

# Task order and archive link in scripts/train_lora.sh and README.md at
# https://github.com/BeyonderXX/TRACE/tree/462e39f616134f4f819efeb3baea8638c03c7db4
TASKS = (
    "C-STANCE",
    "FOMC",
    "MeetingBank",
    "Py150",
    "ScienceQA",
    "NumGLUE-cm",
    "NumGLUE-ds",
    "20Minuten",
)
SPLITS = ("train", "eval", "test")
URL = (
    "https://drive.usercontent.google.com/download?"
    "id=1S0SmU0WEw5okW_XvP2Ns0URflNzZq6sV&export=download&confirm=t"
)
ARCHIVE_SHA256 = "11152d50f8a093b1fc9c6c924ec207915d173b9e2d715396ec8f8a837e2668a8"
SIZES = (5000, 500)


def _manifest(size):
    if size not in SIZES:
        raise ValueError(f"Unknown TRACE size: {size}")
    return json.loads(Path(__file__).with_name(f"trace_{size}.json").read_text(encoding="utf-8"))


def iter_rows(root, task, split):
    """Preserve order, repeated examples, answer rationales and source whitespace."""
    if task not in TASKS or split not in SPLITS:
        raise ValueError(f"Unknown TRACE task or split: {task}/{split}")
    path = Path(root) / task / f"{split}.json"
    with path.open(encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a non-empty JSON list in {path}")
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not all(
            isinstance(row.get(key), str) and row[key].strip() for key in ("prompt", "answer")
        ):
            raise ValueError(f"Invalid prompt or answer in {path} at row {i}")
        yield {"prompt": row["prompt"], "answer": row["answer"]}


def _check_file(path, digest):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"SHA256 mismatch for {path}. Expected the original TRACE release.")


def verify(root, size=5000):
    """Check all 24 original splits, including counts and schema, without network access."""
    manifest = _manifest(size)
    counts = {}
    for task in TASKS:
        counts[task] = {}
        for split in SPLITS:
            name = f"{task}/{split}.json"
            info = manifest[name]
            _check_file(Path(root) / name, info["sha256"])
            count = sum(1 for _ in iter_rows(root, task, split))
            if count != info["rows"]:
                raise ValueError(f"Unexpected row count in {name}")
            counts[task][split] = count
    return counts


def _download(path):
    # Drive can return HTML instead of a ZIP. Always check the downloaded bytes
    # before opening the archive, including when a local archive was supplied.
    context = ssl.create_default_context()
    if not context.cert_store_stats()["x509_ca"]:
        # Some Python distributions don't include a CA bundle.
        try:
            import certifi
        except ImportError:
            pass  # The system CA directory may be loaded lazily.
        else:
            context.load_verify_locations(cafile=certifi.where())
    with urlopen(URL, timeout=120, context=context) as response, path.open("xb") as out:
        shutil.copyfileobj(response, out)


def prepare(root, archive=None, size=5000):
    """Install missing files only. Refuse to overwrite different data at the same path."""
    manifest = _manifest(size)
    prefix = f"TRACE-Benchmark/LLM-CL-Benchmark_{size}/"
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in manifest:
        dest = root / name
        if not dest.exists():
            missing.append(name)
        else:
            _check_file(dest, manifest[name]["sha256"])
    if missing:
        with tempfile.TemporaryDirectory(dir=root) as work:
            if archive is None:
                archive = Path(work) / "TRACE-Benchmark.zip"
                _download(archive)
            _check_file(Path(archive), ARCHIVE_SHA256)
            with zipfile.ZipFile(archive) as source:
                # Read only manifest names. The ZIP also contains three other
                # variants, Finder metadata and optional replay data.
                for name in missing:
                    dest = root / name
                    dest.parent.mkdir(exist_ok=True)
                    temp = Path(work) / "split.json"
                    with source.open(prefix + name) as f, temp.open("xb") as out:
                        shutil.copyfileobj(f, out)
                    _check_file(temp, manifest[name]["sha256"])
                    temp.replace(dest)
    return verify(root, size)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--size", type=int, choices=SIZES, default=5000, help="Training rows per task"
    )
    parser.add_argument("--root", type=Path, default=Path(".cache/trace"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--archive", type=Path, help="Local TRACE-Benchmark.zip for offline preparation"
    )
    mode.add_argument("--verify", action="store_true", help="Validate existing split files offline")
    args = parser.parse_args()
    counts = (
        verify(args.root, args.size) if args.verify else prepare(args.root, args.archive, args.size)
    )
    print(json.dumps(counts, indent=2))
    print(f"Verified TRACE-{args.size} at {args.root}")
    print(
        "The official FOMC eval and test splits overlap. Avoid using FOMC eval for model selection."
    )


if __name__ == "__main__":
    main()
