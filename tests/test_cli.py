import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab08_core import legal_mask
from shoplearn.checkpoint import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.checkpoint = Path(workspace.name) / "run.json"
        self.args = ("--fee", "200", "--seed", "17", "--out", self.checkpoint)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
            capture_output=True, text=True, check=False,
        )

    def success(self, *args):
        result = self.cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return result.stdout

    def assert_cli_error(self, expected, *args):
        result = self.cli(*args)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn(expected, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_resume_in_separate_processes_and_evaluate(self):
        options = ("--alpha", "0.65", "--half-life", "23", "--epsilon", "0.3")
        self.success("train", *self.args, "--days", "73", *options)
        self.success("train", *self.args, "--days", "128", "--resume", self.checkpoint,
                     "--epsilon", "0.3")
        resumed = json.loads(self.success("evaluate", self.checkpoint))

        full = self.checkpoint.with_name("full.json")
        self.success("train", *self.args[:-1], full, "--days", "201", *options)
        self.assertEqual(resumed, json.loads(self.success("evaluate", full)))
        self.assertEqual(resumed["days_trained"], 201)
        self.assertEqual(resumed["fee"], 200)
        self.assertEqual(resumed["seed"], 17)
        self.assertEqual(resumed["regret"], resumed["optimum"] - resumed["score"])

        run = load_checkpoint(self.checkpoint)
        mask = legal_mask(run.env.params)
        self.assertTrue(np.isneginf(run.q[~mask]).all())
        self.assertEqual(resumed["policy"], run.q.argmax(axis=1).tolist())
        bits = np.ascontiguousarray(run.q, dtype="<f8").tobytes()
        self.assertEqual(resumed["q_sha256"], hashlib.sha256(bits).hexdigest())

    def test_compare_reports_three_routes(self):
        result = json.loads(self.success("compare", "--fee", "200", "--days", "12", "--n-seeds", "2"))
        self.assertEqual((result["fee"], result["days"], result["n_seeds"]), (200, 12, 2))
        self.assertEqual(
            [(row["route"], row["runs"]) for row in result["routes"]],
            [("order-up-to sweep", 2), ("value iteration", 1), ("Q-learning", 2)],
        )
        optimum = result["routes"][1]
        self.assertEqual(optimum["regret_mean"], 0.0)
        self.assertEqual(optimum["score_sd"], 0.0)

    def test_invalid_arguments_leave_out_absent(self):
        cases = (("--days", "0"), ("--fee", "-1"), ("--seed", "-1"),
                 ("--alpha", "0"), ("--half-life", "nan"), ("--epsilon", "1.1"))
        for flag, value in cases:
            with self.subTest(flag=flag):
                self.assert_cli_error(flag, "train", *self.args, "--days", "1", flag, value)
                self.assertFalse(self.checkpoint.exists())
        self.assert_cli_error("--days", "train", *self.args)
        self.assert_cli_error("--n-seeds", "compare", "--fee", "0", "--days", "1", "--n-seeds", "1")
        self.assertFalse(self.checkpoint.exists())

    def test_resume_mismatch_and_bad_files_leave_existing_out_untouched(self):
        self.success("train", *self.args, "--days", "6")
        before = self.checkpoint.read_bytes()
        resume = ("train", *self.args, "--days", "1", "--resume")
        for flag, value in (("--fee", "9"), ("--seed", "18"), ("--alpha", "1"),
                            ("--half-life", "inf"), ("--epsilon", "0")):
            with self.subTest(flag=flag):
                self.assert_cli_error(f"{flag} does not match", *resume, self.checkpoint, flag, value)
                self.assertEqual(self.checkpoint.read_bytes(), before)

        bad = self.checkpoint.with_name("bad.json")
        self.assert_cli_error("checkpoint not found", *resume, bad)
        self.assert_cli_error("checkpoint not found", "evaluate", bad)
        bad.write_bytes(before[:25])
        self.assert_cli_error("damaged checkpoint", *resume, bad)
        self.assert_cli_error("damaged checkpoint", "evaluate", bad)
        self.assertEqual(self.checkpoint.read_bytes(), before)
