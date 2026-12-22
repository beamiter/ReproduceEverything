"""Exercise replica and motion coverage without a simulator."""
from copy import deepcopy
import unittest

from replicas import check_points, counts, slot_hold, summarize
from report import validate_torch_point


class ReplicaTests(unittest.TestCase):
    def setUp(self):
        self.clips = [f"clip{i}" for i in range(40)]
        self.rows = [dict(iteration=i, scores=[.86] * 4, failed=[[], [], [], []]) for i in (100, 200, 300, 390)]
        self.rows[1]["failed"] = [[3], [], [3, 4], []]
        self.trial = dict(method="instanttrack", seed=0, protocol="fine", held_from=None, dips=[],
                          recipe_sha256="a"*64,
                          curve=[dict(iteration=r["iteration"], seconds=r["iteration"] / 10, score=.86,
                                      failures=sum(map(len, r["failed"])) / 4) for r in self.rows])

    def test_replica_and_episode_counts_differ(self):
        result = counts(self.rows, self.clips)
        self.assertEqual(result["failed_replicas_histogram"], [3, 0, 1, 0, 0])
        self.assertEqual(result["failed_by_clip"], {"clip3": 2, "clip4": 1})
        self.assertEqual(result["failed_episodes"], 3)

    def test_fixed_slot_never_switches_replicas_or_counts_off_grid(self):
        self.rows[0]["scores"] = [.86, .8199996, .86, .86]
        curve = self.trial["curve"]
        self.assertEqual(slot_hold(curve, self.rows, 1)["iteration"], 100)
        self.rows[0]["scores"][1] = .8199994
        self.assertIsNone(slot_hold(curve, self.rows, 1))
        self.assertIsNone(slot_hold(curve, self.rows, 2))

    def test_offline_rejects_deleted_or_inconsistent_evidence(self):
        data = dict(clips=self.clips, runs={"t": dict(points=self.rows, raw_sha256="f"*64)})
        group, = summarize({"t": self.trial}, data)
        self.assertEqual(group["holds"][0]["fixed_slot_s"], [None, 10., None, 10.])
        self.assertIsNone(group["official_s"])
        with self.assertRaisesRegex(ValueError, "trial coverage"):
            summarize({"t": self.trial, "u": self.trial}, data)
        with self.assertRaisesRegex(ValueError, "checkpoint coverage"):
            check_points(self.trial, self.rows[:-1], self.clips)
        for failed in ([[3], [], [3, 3], []], [[3], [], [3, 40], []], [[3], [], [], []]):
            rows = deepcopy(self.rows)
            rows[1]["failed"] = failed
            with self.assertRaisesRegex(ValueError, "replica failures"):
                check_points(self.trial, rows, self.clips)
        self.rows[1]["scores"][1] = float("nan")
        with self.assertRaisesRegex(ValueError, "replica returns"):
            check_points(self.trial, self.rows, self.clips)

    def test_unrounded_returns_and_duplicate_motion_names(self):
        row = dict(norm_return="0.860000", n_failed="0.25", failed="clip0")
        motion = dict(clips=40, names=self.clips, frames=441140)
        reps = [dict(norm_return=.86, failed=[], n_failed=0) for _ in range(4)]
        reps[0].update(failed=["clip0"], n_failed=1)
        raw = dict(layout=dict(n_worlds=160, group=[100], reps=4, motion=motion),
                   reps=reps, per_clip=dict.fromkeys(self.clips, .86), norm_return=.86,
                   failed=["clip0"], n_failed=.25)
        validate_torch_point(raw, row, [100], 4)
        with self.assertRaisesRegex(ValueError, "evaluation group"):
            validate_torch_point(raw, row, [100, 200], 4)
        with self.assertRaisesRegex(ValueError, "per-replica"):
            validate_torch_point(raw, dict(row, failed="clip0|clip0"), [100], 4)
        reps[0]["failed"].append("clip0")
        with self.assertRaisesRegex(ValueError, "per-replica"):
            validate_torch_point(raw, row, [100], 4)
        reps[0]["failed"].pop()
        reps[0]["norm_return"] += 1e-7
        with self.assertRaisesRegex(ValueError, "per-replica"):
            validate_torch_point(raw, row, [100], 4)


if __name__ == "__main__":
    unittest.main()
