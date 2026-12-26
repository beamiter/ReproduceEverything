"""Regression checks for the published episodes, scores and checkpoint selection."""

from copy import deepcopy
import json
from pathlib import Path
import struct
import subprocess
import sys
import unittest
from unittest.mock import patch

if __package__:
    from . import policy_audit as policy
else:
    import policy_audit as policy


class PolicyAudit(unittest.TestCase):
    def test_cli_from_another_directory(self):
        run = subprocess.run([sys.executable, policy.__file__, "--json"], cwd=Path(__file__).parent,
                             capture_output=True, text=True, check=True)
        results = json.loads(run.stdout)
        pg = results["playground"]
        self.assertEqual((pg["upright"], pg["reached"], pg["final_success"]), (15, 2, 0))
        self.assertEqual(results["pusht"]["verified_steps"], 13420)
        self.assertEqual(results["pusht"]["julia_success"], 14)
        self.assertEqual(results["pusht"]["different_outcomes"], [])
        self.assertEqual(results["act"]["left_holds"], 100)
        self.assertEqual(results["act"]["verified_steps"], 30000)
        walker = results["tdmpc2"]
        self.assertEqual(walker["selected_updates"], 500)
        for split, n in (("primary", 20), ("fresh", 100)):
            self.assertEqual(walker[split]["initial"]["falls"], n)
            for name in ("trained", "td"):
                self.assertEqual(walker[split][name]["walk_successes"], n)
                self.assertEqual(walker[split][name]["falls"], 0)

    def test_seeds_must_match_exactly_in_any_order(self):
        self.assertEqual(len(policy.indexed([{"seed": 2}, {"seed": 1}], (1, 2), "pair")), 2)
        for seeds in ((1, 1, 2), (1, 3), (2,), (True, 2), (1., 2)):
            with self.subTest(seeds=seeds), self.assertRaisesRegex(ValueError, "seeds"):
                policy.indexed([{"seed": s} for s in seeds], (1, 2), "pair")

    def mutated(self, filename, change):
        read = policy.read

        def edit(path):
            data = read(path)
            if path.name == filename:
                change(data)
            return data
        return patch.object(policy, "read", edit)

    def test_distinguish_reaching_from_final_success(self):
        def change(data):
            data["results"]["leap_reorient"]["runs"]["z90"]["final_success"] = True

        with self.mutated("evaluation.json", change), self.assertRaisesRegex(ValueError, "final_success"):
            policy.playground(policy.ROOT/"playground/results")

    def test_check_pusht_against_archive(self):
        with self.mutated("evaluation.json", lambda d: d["episodes"][0].update(score=1.0)), \
                self.assertRaisesRegex(ValueError, "100000 / score"):
            policy.pusht(policy.ROOT/"pusht/results")

    def test_act_reward_and_last_hold_are_separate(self):
        for field, value in (("first_success", 1), ("hold_steps", 300), ("total", 0)):
            with self.subTest(field=field), self.mutated("evaluation.json", lambda d: d[0].update({field: value})), \
                    self.assertRaisesRegex(ValueError, "ACT 1000"):
                policy.handoff(policy.ROOT/"act/results/handoff")

    def test_act_rejects_invalid_controls_and_nonfinite_poses(self):
        for slot, value in ((23, 1.0), (38, float("nan")), (38*300+18, float("inf"))):
            frames = bytearray(301*38*4)
            struct.pack_into("<f", frames, slot*4, value)
            with self.subTest(slot=slot), self.assertRaisesRegex(ValueError, "invalid"):
                policy.handoff_frames(frames, "ACT")

    def test_rise_parameters_must_match_the_trained_source(self):
        for change in (lambda d: d[1].pop(), lambda d: d[0].reverse()):
            with self.mutated("rise.json", change), self.assertRaisesRegex(ValueError, "TD rise"):
                policy.walker(policy.ROOT/"tdmpc2/results/scratch")

    def test_walker_checks_each_episode_before_summary(self):
        data = policy.read(policy.ROOT/"tdmpc2/results/scratch/td/primary.json")
        for field, value in (("falls", 1), ("tail_lead_changes", 0), ("tail_speed_m_s", -1),
                             ("return_error", 1e-6), ("final_height_m", float("inf")), ("score", 10.0), ("seed", 601)):
            rows = deepcopy(data["episodes"])
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "primary td"):
                policy.walker_group(rows, data["groups"]["td"], policy.scratch.PRIMARY, "primary td")

    def test_validate_selection_and_checkpoint_identity(self):
        for change in (lambda d: d.update(selected=1000),
                       lambda d: d["rows"][0].update(sha256="bad"),
                       lambda d: d["rows"][0]["trials"][0].update(seed=1)):
            with self.mutated("selection.json", change), self.assertRaisesRegex(ValueError, "TD"):
                policy.selection(policy.ROOT/"tdmpc2/results/scratch/td")

    def test_no_lookahead_or_official_weights_declared(self):
        for key, value in (("official_weights", True), ("preview_steps", 1), ("env_steps", 501)):
            with self.mutated("fresh.json", lambda d: d["declared_budget_per_episode"].update({key: value})), \
                    self.assertRaisesRegex(ValueError, key):
                policy.walker(policy.ROOT/"tdmpc2/results/scratch")


if __name__ == "__main__":
    unittest.main()
