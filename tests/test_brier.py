import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CLI = Path(__file__).resolve().parents[1] / "brier.py"

class BrierCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "forecasts.jsonl"

    def call(self, *args, ok=True):
        p = subprocess.run([sys.executable, str(CLI), "--file", str(self.path),
                            *args], capture_output=True, text=True)
        self.assertEqual(p.returncode == 0, ok, p.stderr)
        return json.loads(p.stdout) if ok else p.stderr

    def test_hand_computed_scores(self):
        self.call("log", "a", ".8")
        self.call("log", "b", ".3")
        self.call("log", "pending", ".9")
        self.call("resolve", "a", "1", "--source", "fixture")
        self.call("resolve", "b", "0", "--source", "fixture")
        report = self.call("score")
        self.assertEqual(report["resolved"], 2)
        self.assertEqual(report["pending"], 1)
        self.assertAlmostEqual(report["brier"], .065)
        self.assertAlmostEqual(report["log_loss"], -math.log(.8 * .7) / 2)
        self.assertAlmostEqual(report["baseline_brier"], .25)
        self.assertAlmostEqual(report["baseline_log_loss"], math.log(2))

    def test_perfect_and_impossible(self):
        self.call("log", "a", "1")
        self.call("resolve", "a", "1", "--source", "fixture")
        self.assertEqual(self.call("score")["log_loss"], 0)
        self.call("log", "b", "0")
        self.call("resolve", "b", "1", "--source", "fixture")
        report = self.call("score")
        self.assertIsNone(report["log_loss"])
        self.assertTrue(report["infinite_log_loss"])
        self.assertEqual(report["brier"], .5)

    def test_duplicate_and_unknown_do_not_modify_log(self):
        self.call("log", "x", ".4")
        before = self.path.read_bytes()
        self.call("log", "x", ".8", ok=False)
        self.call("resolve", "missing", "1", "--source", "fixture", ok=False)
        self.assertEqual(self.path.read_bytes(), before)
        self.call("resolve", "x", "0", "--source", "fixture")
        before = self.path.read_bytes()
        self.call("resolve", "x", "1", "--source", "fixture", ok=False)
        self.assertEqual(self.path.read_bytes(), before)

    def test_invalid_probability_and_outcome(self):
        for p in ("nan", "inf", "-.01", "1.001"):
            self.call("log", "x", p, ok=False)
        self.call("log", "x", ".1")
        self.call("resolve", "x", "2", "--source", "fixture", ok=False)
        self.assertEqual(self.call("score")["pending"], 1)

    def test_empty_and_filter(self):
        self.assertIsNone(self.call("score")["brier"])
        self.call("log", "a", ".2", "--estimator", "one")
        self.call("log", "b", ".8", "--estimator", "two")
        self.call("resolve", "b", "1", "--source", "fixture")
        self.assertEqual(self.call("score", "--estimator", "one")["pending"], 1)
        self.assertEqual(self.call("score", "--estimator", "one")["resolved"], 0)
        self.assertEqual(self.call("score", "--estimator", "two")["resolved"], 1)

    def test_corrupt_log_rejected(self):
        self.path.write_text('{"kind":"forecast"}\n', encoding="utf-8")
        self.call("score", ok=False)
        self.call("log", "x", ".8", ok=False)

    def test_lock_prevents_concurrent_write(self):
        self.path.with_suffix(".jsonl.lock").touch()
        self.call("log", "x", ".8", ok=False)
        self.assertFalse(self.path.exists())

    def test_log_records_are_append_only(self):
        self.call("log", "x", ".4")
        first = self.path.read_bytes()
        self.call("resolve", "x", "1", "--source", "local evidence")
        self.assertTrue(self.path.read_bytes().startswith(first))
        rows = [json.loads(l) for l in self.path.read_text().splitlines()]
        self.assertEqual([r["kind"] for r in rows], ["forecast", "resolution"])
        self.assertEqual(rows[1]["source"], "local evidence")
        self.assertTrue(all(r["recorded_at"].endswith("+00:00") for r in rows))

if __name__ == "__main__":
    unittest.main()
