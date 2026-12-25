"""Synthetic report and checkpoint fixtures for verify_nabla_stability.py."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from verify_nabla_stability import summarize


def trial(score, steps=75, failed=False):
    return dict(clip=1, start=1, steps=steps, requested=steps, failed=failed, normalized_return=score)


def candidate(i, score, failed=False):
    return dict(iteration=i, evaluations=[trial(score, failed=failed)], completed=int(not failed),
                mean_return=score, worst_return=score, mean_completion=1)


class StabilityTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.write("seed2", 0.981)
        self.write("legacy", 0.88)
        self.write("seed1", 0.99)

    def folder(self, label):
        return self.root / label / "nablamimic"

    def write(self, label, score, failed=False):
        folder = self.folder(label)
        folder.mkdir(parents=True, exist_ok=True)
        legacy = label == "legacy"
        seed = 1 if legacy else int(label[4:])
        cfg = dict(objective="bootstrap" if legacy else "window", seed=seed,
                   horizon=3, target_rms=0.02, exploration=0.1, gamma=0.99)
        row = dict(collection=dict(transitions=16), samples=12, gradient_rms=0.01, target_rms=0.02,
                   losses=[0.0004, 0.00038, 0.00035, 0.00032], critic_loss=0.01,
                   reward_return=0.2, bootstrap_return=0.3 if legacy else 0, window_return=0.5 if legacy else 0.2)
        candidates = [candidate(0, 0.985), candidate(15, 0.96 if legacy else 0.988),
                      candidate(30, score, failed)]
        winner = max(candidates, key=lambda c: (c["completed"], c["mean_return"]))["iteration"]
        selection = dict(source="validation", clips=["both.npz"], every=15, candidates=candidates,
                         best_iteration=winner, reload_matches=True)
        report = dict(name="nablamimic", smoke=True, pilot=False, fps=60, updates=30, world_updates=0,
                      controller="g1_balance", balance_clips=True, nabla_update=cfg, history=[row] * 30,
                      reload_matches=True, before=[trial(0.98, 45)], prefix=[trial(0.99, 25)],
                      evaluations=[trial(score, 45)], selection=selection)
        first, last = f"initial{seed}", f"final{label}"
        (folder / "initial.jls").write_text(first)
        (folder / "policy.jls").write_text(last)
        (folder / "best.jls").write_text({0: first, 15: f"middle{label}", 30: last}[winner])
        (folder / "report.json").write_text(json.dumps(report))

    def test_last_iteration_and_order(self):
        result = summarize(self.root)
        self.assertEqual(result["legacy"]["best_iteration"], 0)
        self.assertEqual([r["best_iteration"] for r in result["seeds"]], [30, 15])
        self.assertEqual([r["final_return"] for r in result["seeds"]], [0.99, 0.981])
        self.assertAlmostEqual(result["seed1_gain"], 0.11)
        self.assertAlmostEqual(result["window_mean"]["final_return"], 0.9855)
        self.assertAlmostEqual(result["window_mean"]["change"], 0.0005)
        self.write("seed10", 0.98)
        self.write("seed3", 0.982)
        self.assertEqual([r["seed"] for r in summarize(self.root)["seeds"]], [1, 2, 3, 10])
        self.write("seed10", 0.979)
        with self.assertRaises(ValueError):
            summarize(self.root)

    def test_thresholds_and_final_step_failure(self):
        self.write("legacy", 0.94)
        with self.assertRaises(ValueError):
            summarize(self.root)
        self.assertAlmostEqual(summarize(self.root, min_gain=0.049)["seed1_gain"], 0.05)
        self.write("legacy", 0.88)
        self.write("seed2", 0.99, failed=True)
        with self.assertRaises(ValueError):
            summarize(self.root)
        self.write("seed2", 0.97999)
        with self.assertRaises(ValueError):
            summarize(self.root)

    def test_checkpoints_must_match_the_reported_winner(self):
        for label, name, source in (("seed2", "policy", "best"), ("legacy", "best", "policy"),
                                    ("seed1", "policy", "initial"), ("seed1", "best", "initial"),
                                    ("seed1", "initial", "unrelated"), ("seed2", "initial", "seed1"),
                                    ("seed2", "policy", "legacy")):
            folder = self.folder(label)
            file = folder / (name + ".jls")
            saved = file.read_bytes()
            other = folder / (source + ".jls")
            if source in ("seed1", "legacy"):
                other = self.folder(source) / file.name
            file.write_bytes(other.read_bytes() if other.exists() else b"unrelated")
            with self.subTest(label=label, name=name), self.assertRaises(ValueError):
                summarize(self.root)
            file.write_bytes(saved)

    def test_reject_inconsistent_training_and_validation(self):
        for label, path, value in (
                ("seed2", ("nabla_update", "seed"), 1),
                ("seed1", ("nabla_update", "objective"), "bootstrap"),
                ("legacy", ("nabla_update", "objective"), "window"),
                ("legacy", ("nabla_update", "exploration"), 0),
                ("seed1", ("nabla_update", "gamma"), 0.95),
                ("seed1", ("threads",), 2),
                ("seed1", ("before", 0, "normalized_return"), 0.9),
                ("seed1", ("selection", "candidates", 0), candidate(0, 0.984)),
                ("seed2", ("selection", "source"), "training"),
                ("seed1", ("selection", "clips"), ["left.npz"]),
                ("seed1", ("selection", "candidates", -1, "mean_return"), 0.998),
                ("seed2", ("history", 5, "bootstrap_return"), 1),
                ("seed1", ("updates",), 29),
                ("seed1", ("reload_matches",), False)):
            file = self.folder(label) / "report.json"
            saved = file.read_text()
            report = obj = json.loads(saved)
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            file.write_text(json.dumps(report))
            with self.subTest(label=label, path=path), self.assertRaises(ValueError):
                summarize(self.root)
            file.write_text(saved)

    def test_missing_required_input(self):
        folder = self.folder("seed2")
        (folder / "initial.jls").unlink()
        with self.assertRaises(ValueError):
            summarize(self.root)
        folder.parent.rename(self.root / "other")
        with self.assertRaises(ValueError):
            summarize(self.root)


if __name__ == "__main__":
    unittest.main()
