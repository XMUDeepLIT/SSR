"""Offline loader and extraction tests with a miniature in-memory TRACE release."""

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from trace_ssr import data


class TraceDataTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "trace"

    def test_published_protocol(self):
        self.assertEqual(
            data.TASKS,
            (
                "C-STANCE",
                "FOMC",
                "MeetingBank",
                "Py150",
                "ScienceQA",
                "NumGLUE-cm",
                "NumGLUE-ds",
                "20Minuten",
            ),
        )
        for size, totals in [(5000, (40000, 7588, 7794)), (500, (4000, 741, 781))]:
            manifest = data._manifest(size)
            self.assertEqual(len(manifest), 24)
            for split, expected in zip(("train", "eval", "test"), totals):
                counts = [manifest[f"{t}/{split}.json"]["rows"] for t in data.TASKS]
                self.assertEqual(sum(counts), expected)
                if split == "train":
                    self.assertEqual(counts, [size] * 8)

    def test_original_rows_and_only_expected_files(self):
        rows = [{"prompt": "  甲\n", "answer": " A\nwhy "}] * 2
        raw = json.dumps(rows, ensure_ascii=False).encode("utf-8")
        manifest = {
            k: {"rows": 2, "sha256": hashlib.sha256(raw).hexdigest()} for k in data._manifest(500)
        }
        prefix = "TRACE-Benchmark/LLM-CL-Benchmark_500/"
        archive = self.root.parent / "release.zip"
        with zipfile.ZipFile(archive, "w") as z:
            for name in manifest:
                z.writestr(prefix + name, raw)
            z.writestr(prefix + "Lima/train.json", b"[]")
            z.writestr("../outside", b"unused")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        with (
            patch.object(data, "_manifest", return_value=manifest),
            patch.object(data, "ARCHIVE_SHA256", digest),
        ):
            counts = data.prepare(self.root, archive, size=500)
            self.assertEqual(counts["ScienceQA"]["eval"], 2)
            self.assertEqual(list(data.iter_rows(self.root, "ScienceQA", "train")), rows)
            self.assertFalse((self.root / "Lima").exists())
            self.assertFalse((self.root.parent / "outside").exists())
            with patch.object(data, "_download", side_effect=AssertionError):
                self.assertEqual(data.prepare(self.root, size=500), counts)
            edited = self.root / "C-STANCE" / "train.json"
            edited.write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                data.prepare(self.root, archive, size=500)
            self.assertEqual(edited.read_bytes(), b"[]")

    def test_reject_invalid_archive_before_unpacking(self):
        archive = self.root.parent / "bad.zip"
        archive.write_bytes(b"<html>not a zip</html>")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            data.prepare(self.root, archive, size=500)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_reject_invalid_rows_and_splits(self):
        with self.assertRaisesRegex(ValueError, "Unknown TRACE"):
            data.prepare(self.root, size=42)
        with self.assertRaisesRegex(ValueError, "Unknown TRACE"):
            list(data.iter_rows(self.root, "Py150", "dev"))
        folder = self.root / "FOMC"
        folder.mkdir(parents=True)
        for rows in (
            [],
            {},
            [{}],
            ["string"],
            [{"prompt": "x", "answer": 1}],
            [{"prompt": " ", "answer": "A"}],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                (folder / "test.json").write_text(json.dumps(rows), encoding="utf-8")
                list(data.iter_rows(self.root, "FOMC", "test"))
