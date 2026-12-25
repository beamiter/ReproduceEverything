"""Regression checks for the optional full-clip and command profile reports."""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from verify_mimic_runs import audit_profile, audit_selection


def candidate(iteration, failed):
    rows = [dict(clip=1, start=1, steps=1, requested=1, failed=False, normalized_return=0.5),
            dict(clip=2, start=1, steps=3, requested=3, failed=failed,
                 normalized_return=1.0 if failed else 0.75)]
    return dict(iteration=iteration, evaluations=rows, completed=1 if failed else 2,
                mean_completion=1, mean_return=0.75 if failed else 0.625, worst_return=0.5)


class SelectionTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.checkpoint = self.directory / "best.jls"
        self.checkpoint.write_bytes(b"only the hash is needed")
        self.data = dict(every=2, source="validation", clips=["a.npz", "b.npz"],
                         candidates=[candidate(0, True), candidate(2, False), candidate(3, False)],
                         best_iteration=2, reload_matches=True)

    def test_last_step_fall_loses_and_ties_keep_the_first(self):
        self.assertEqual(audit_selection(self.data, self.directory, 3)["best_iteration"], 2)
        for wrong in (0, 3):
            with self.assertRaises(ValueError):
                audit_selection(dict(self.data, best_iteration=wrong), self.directory, 3)
        self.checkpoint.unlink()
        with self.assertRaises(ValueError):
            audit_selection(self.data, self.directory, 3)

    def test_bad_horizons_statistics_and_missing_final_iteration(self):
        for key, value in (("iteration", 1), ("completed", 1), ("mean_return", 0.75),
                           ("worst_return", 0.25), ("mean_completion", 0.5)):
            data = deepcopy(self.data)
            data["candidates"][1][key] = value
            with self.assertRaises(ValueError):
                audit_selection(data, self.directory, 3)
        for patch in (dict(steps=1), dict(steps=2, requested=2), dict(start=2),
                      dict(clip=1), dict(normalized_return=float("nan"))):
            data = deepcopy(self.data)
            data["candidates"][-1]["evaluations"][1].update(patch)
            with self.assertRaises(ValueError):
                audit_selection(data, self.directory, 3)
        self.data["candidates"].pop()
        with self.assertRaises(ValueError):
            audit_selection(self.data, self.directory, 3)

    def test_float32_scores_round_tripped_through_json(self):
        # Float64(0.1f0) + Float64(0.3f0) beats 2 * Float64(0.2f0).
        # Averaging the JSON decimals directly would tie, then favor the
        # second candidate's better minimum.
        for i, row in enumerate(self.data["candidates"]):
            a, b = (0.1, 0.3) if i == 0 else (0.2, 0.2)
            row.update(completed=2, worst_return=a,
                       mean_return=0.20000000670552254 if i == 0 else 0.20000000298023224)
            row["evaluations"][0]["normalized_return"] = a
            row["evaluations"][1].update(failed=False, normalized_return=b)
        self.data["best_iteration"] = 0
        self.assertEqual(audit_selection(self.data, self.directory, 3)["best_iteration"], 0)


class ProfileTest(unittest.TestCase):
    def test_errors_use_observed_steps_only(self):
        commands = [[0, 0, 0], [0.4, 0, 0], [0.1, 0, 0.5], [0, -0.25, -0.5], [0, 0, 0]]
        rows = []
        for i, command in enumerate(commands):
            rows.append(dict(velocity=command, requested=[50, 150, 100, 100, 100][i],
                             steps=[50, 10, 0, 0, 0][i], mean_velocity_error=i if i < 2 else None,
                             mean_yaw_rate_error=0.25 if i < 2 else None,
                             status=["completed", "fall", "unreached", "unreached", "unreached"][i]))
        trial = dict(segments=rows, requested=500, steps=60, failed=True, status="fall",
                     origin=[0, 0], mean_velocity_error=1/6, mean_yaw_rate_error=0.25)
        profile = dict(before=trial, after=deepcopy(trial), reload_matches=True)
        self.assertEqual(audit_profile(profile), profile)
        for patch in (dict(steps=500), dict(mean_velocity_error=0.5), dict(failed=False)):
            with self.assertRaises(ValueError):
                audit_profile(dict(profile, after=dict(trial, **patch)))
        profile["after"]["segments"][2]["mean_yaw_rate_error"] = 0
        with self.assertRaises(ValueError):
            audit_profile(profile)


if __name__ == "__main__":
    unittest.main()
