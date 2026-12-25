"""Native replay selection checks using opaque, deliberately tiny checkpoints."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from verify_mimic_runs import audit_selection, sha
from verify_nabla_selection import verify


class ReplaySelectionTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.run_dir, self.out = root / "run", root / "out"
        self.run_dir.mkdir()
        self.out.mkdir()
        self.xml, *self.clips = [root / name for name in ("g1.xml", "a.npz", "b.npz")]
        for file in [self.xml, *self.clips]:
            file.write_text(file.name)
        self.report = dict(name="nablamimic", fps=60, updates=5, history=[{}] * 5, selection={},
                           snapshots=dict(every=1, iterations=[1, 2, 3, 4]),
                           nabla_update=dict(policy_ema=0.95), online={})
        self.data = dict(engine="native", training_engine="mujoco", fps=60, updates=5, xml_sha256=sha(self.xml),
                         every=2, weights="both", rank="worst", reload_matches=True, candidates=[],
                         clips=[dict(name=f.name, sha256=sha(f)) for f in self.clips])
        self.add(0, "initial", 0.25, 0.5)
        self.add(2, "policy", 0.5, 1.0)
        self.add(2, "online", 0.625, 0.625)
        self.add(4, "policy", 0.625, 0.625)
        self.add(4, "online", 0.875, 0.875, failed=True)
        self.add(5, "policy", 0.5, 0.75)
        self.add(5, "online", 0.5, 0.75)
        self.choose(2)
        self.save_report()

    def add(self, i, name, a, b, failed=False):
        directory = self.run_dir if i in (0, 5) else self.run_dir / "snapshots" / str(i)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}.jls"
        path.write_text(f"{i}-{name}")
        rows = [dict(clip=1, start=1, requested=8, steps=8, failed=failed, normalized_return=a),
                dict(clip=2, start=1, requested=12, steps=12, failed=False, normalized_return=b)]
        item = dict(iteration=i, weights=name, sha256=sha(path), evaluations=rows, completed=2 - int(failed),
                    mean_return=(a + b) / 2, worst_return=min(a, b), mean_completion=1)
        self.data["candidates"].append(item)

    def choose(self, index):
        best = self.data["candidates"][index]
        self.data.update(best_iteration=best["iteration"], best_weights=best["weights"],
                         checkpoint_sha256=best["sha256"])
        (self.out / "policy.jls").write_text(f"{best['iteration']}-{best['weights']}")

    def save_report(self, **patch):
        file = self.run_dir / "report.json"
        file.write_text(json.dumps(dict(self.report, **patch)))
        self.data["report_sha256"] = sha(file)

    def check(self, **patch):
        (self.out / "selection.json").write_text(json.dumps(dict(self.data, **patch)))
        return verify(self.run_dir, self.out, self.xml, self.clips)

    def test_replay_and_training_use_the_same_ranking(self):
        result = self.check()
        self.assertEqual((result["candidate_count"], result["best_iteration"], result["best_weights"]),
                         (7, 2, "online"))
        # A tied later policy and a higher score with a final-step fall both lose.
        for i in (3, 4):
            self.choose(i)
            with self.assertRaises(ValueError):
                self.check()
        self.choose(1)
        self.assertEqual(self.check(rank="mean")["best_weights"], "policy")

        (self.run_dir / "best.jls").write_bytes(b"best")
        rows = [c for c in self.data["candidates"] if c["weights"] != "online"]
        selection = dict(every=2, source="validation", clips=["a", "b"], reload_matches=True,
                         candidates=rows, best_iteration=2)
        self.assertNotIn("rank", audit_selection(selection, self.run_dir, 5))
        for rank, i in (("mean", 2), ("worst", 4)):
            result = audit_selection(dict(selection, rank=rank, best_iteration=i), self.run_dir, 5)
            self.assertEqual(result["rank"], rank)
        for rank in ("worst", "max", None):
            with self.assertRaises(ValueError):
                audit_selection(dict(selection, rank=rank), self.run_dir, 5)

    def test_subset_and_final_only_without_snapshots(self):
        rows = self.data["candidates"]
        self.save_report(snapshots=dict(every=2, iterations=[2, 4]))
        online = [c for c in rows if c["weights"] != "policy"]
        self.assertEqual(self.check(weights="online", candidates=online)["candidate_count"], 4)
        del self.report["snapshots"], self.report["online"], self.report["nabla_update"]
        self.save_report(engine="native", selection=None)
        self.choose(5)
        self.data.update(training_engine="native", every=6, weights="policy", candidates=[rows[5]])
        self.assertEqual(self.check()["best_iteration"], 5)

    def test_reject_wrong_metadata_and_source_schedule(self):
        for key, value in (("engine", "mujoco"), ("training_engine", "native"), ("fps", 60.0),
                           ("updates", 4), ("rank", "max"), ("every", True), ("weights", "initial"),
                           ("best_iteration", 2.0), ("best_weights", "policy"), ("reload_matches", 1),
                           ("xml_sha256", ""), ("report_sha256", ""), ("checkpoint_sha256", ""),
                           ("clips", self.data["clips"][::-1])):
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.check(**{key: value})
        for patch in (dict(name="xmimic"), dict(online=None), dict(selection=None), dict(history=[]),
                      dict(nabla_update=dict(policy_ema=1)), dict(nabla_update={}),
                      dict(snapshots=None), dict(snapshots=dict(every=1, iterations=[1, 2, 4])),
                      dict(snapshots=dict(every=3, iterations=[3]))):
            self.save_report(**patch)
            with self.subTest(source=patch), self.assertRaises(ValueError):
                self.check()
        del self.report["snapshots"]
        self.save_report()
        with self.assertRaises(ValueError):
            self.check()

    def test_same_checkpoint_and_same_score_keep_policy_first(self):
        rows = self.data["candidates"]
        (self.run_dir / "online.jls").write_bytes((self.run_dir / "policy.jls").read_bytes())
        rows[-1]["sha256"] = rows[-2]["sha256"]
        self.data.update(every=5, candidates=[rows[0], *rows[-2:]])
        self.choose(1)
        self.assertEqual(self.check()["best_weights"], "policy")
        with self.assertRaises(ValueError):
            self.check(best_weights="online")
        rows[-1]["evaluations"][1]["normalized_return"] = 0.5
        rows[-1]["mean_return"] = 0.5
        with self.assertRaises(ValueError):
            self.check()

    def test_every_input_and_copy_is_bound_to_the_result(self):
        for file in (self.xml, self.clips[1], self.run_dir / "report.json", self.run_dir / "initial.jls",
                     self.run_dir / "snapshots/4/online.jls", self.run_dir / "policy.jls", self.out / "policy.jls"):
            saved = file.read_bytes()
            file.write_bytes(saved + b" ")
            with self.subTest(file=file), self.assertRaises(ValueError):
                self.check()
            file.write_bytes(saved)
        self.clips[1].write_bytes(self.clips[0].read_bytes())
        self.data["clips"][1]["sha256"] = sha(self.clips[1])
        with self.assertRaises(ValueError):
            self.check()

    def test_candidate_order_shape_and_denominators(self):
        rows = self.data["candidates"]
        for broken in (rows[:-1], rows + [rows[-1]], [rows[0], rows[2], rows[1], *rows[3:]]):
            with self.assertRaises(ValueError):
                self.check(candidates=broken)
        for patch in (dict(sha256=""), dict(iteration=4.0), dict(completed=2), dict(mean_return=0.7)):
            changed = deepcopy(rows)
            changed[4].update(patch)
            with self.subTest(candidate=patch), self.assertRaises(ValueError):
                self.check(candidates=changed)
        for patch in (dict(start=2), dict(steps=6, requested=6), dict(clip=2), dict(steps=1)):
            changed = deepcopy(rows)
            changed[4]["evaluations"][0].update(patch)
            if patch == {"steps": 1}:
                changed[4]["mean_completion"] = (1 / 8 + 1) / 2
            with self.subTest(trial=patch), self.assertRaises(ValueError):
                self.check(candidates=changed)


if __name__ == "__main__":
    unittest.main()
