import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lab08_core import InventoryEnv
from shoplearn.checkpoint import load_checkpoint, save_checkpoint
from shoplearn.training import Settings, Training


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.path = Path(workspace.name) / "run.json"

    def test_resume_near_and_on_episode_boundary_without_replay(self):
        settings = Settings(fee=200, seed=42, alpha=0.7, half_life=13.5, epsilon=0.4)
        split = Training.start(settings)
        split.advance(99)
        save_checkpoint(self.path, split)

        for days in (1, 139):
            with patch.object(InventoryEnv, "step", autospec=True,
                              side_effect=InventoryEnv.step) as step:
                split = load_checkpoint(self.path)
                split.advance(days)
                self.assertEqual(step.call_count, days)
            save_checkpoint(self.path, split)

        whole = Training.start(settings)
        whole.advance(239)
        whole_path = self.path.with_name("whole.json")
        save_checkpoint(whole_path, whole)
        self.assertEqual(self.path.read_bytes(), whole_path.read_bytes())

    def test_infinite_half_life_and_large_seed_round_trip(self):
        settings = Settings(fee=0, seed=2**66 + 3, half_life=float("inf"))
        training = Training.start(settings)
        training.advance(41)
        save_checkpoint(self.path, training)
        restored = load_checkpoint(self.path)
        self.assertEqual(restored.settings, settings)
        self.assertEqual(restored.q.tobytes(), training.q.tobytes())

    def test_checkpoint_read_errors(self):
        with self.assertRaisesRegex(ValueError, "checkpoint not found"):
            load_checkpoint(self.path)

        training = Training.start(Settings(fee=1, seed=7))
        training.advance(5)
        save_checkpoint(self.path, training)
        original = self.path.read_text(encoding="utf-8")

        self.path.write_text(original[:100], encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "damaged checkpoint"):
            load_checkpoint(self.path)

        data = json.loads(original)
        data["state"]["legal_q"][0] += 1
        self.path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "damaged checkpoint"):
            load_checkpoint(self.path)

        data = json.loads(original)
        data["version"] += 1
        self.path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unsupported checkpoint version"):
            load_checkpoint(self.path)
