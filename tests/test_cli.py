import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from critic_rag.cli import main

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_end_to_end_and_repeatability(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory) / "run.jsonl"
            args = ["--data", str(ROOT / "data/demo.jsonl"), "--output", str(output)]
            self.assertEqual(main(args), 0)
            first = output.read_bytes()
            self.assertEqual(main(args), 0)
            self.assertEqual(first, output.read_bytes())
            rows = [json.loads(line) for line in first.splitlines()]
            summary = json.loads(output.with_suffix(".summary.json").read_text())
            journal = [json.loads(line) for line in output.with_suffix(".judges.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertEqual(len(journal), 4)
            self.assertTrue(all(row["demonstration"] for row in rows + journal))
            self.assertTrue(summary["demonstration"])
            self.assertEqual(summary["mean_f1_C_minus_B"], 0.25)
            self.assertEqual(set(summary["split"]["evaluation_ids"]), {row["id"] for row in rows})

    def test_invalid_judge_is_written_and_cli_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            output = Path(directory) / "run.jsonl"
            with patch("critic_rag.demo.DemoJudge.complete", return_value="malformed"):
                code = main(["--data", str(ROOT / "data/demo.jsonl"), "--output", str(output)])
            self.assertEqual(code, 1)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(row["status"] == "error" for row in rows))
            self.assertTrue(all(row["verdict"] is None for row in rows))
            self.assertTrue(all(row["judge_raw"] == "malformed" for row in rows))
            summary = json.loads(output.with_suffix(".summary.json").read_text())
            self.assertEqual(summary["errors"], 4)
            self.assertIsNone(summary["mean_f1_C_minus_B"])

    def test_tuning_examples_never_enter_evaluation(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory) / "run.jsonl"
            self.assertEqual(main(["--data", str(ROOT / "data/demo.jsonl"), "--output", str(output),
                                   "--tuning-size", "1", "--limit", "2"]), 0)
            summary = json.loads(output.with_suffix(".summary.json").read_text())
            self.assertEqual(summary["attempted"], 2)
            self.assertEqual(len(summary["split"]["tuning_ids"]), 1)
            self.assertTrue(set(summary["split"]["tuning_ids"]).isdisjoint(summary["split"]["evaluation_ids"]))
