"""Regression checks for the published episodes, scores and checkpoint selection."""

from copy import deepcopy
from itertools import groupby, product
import json
import math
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

    def test_pusht_pairs_from_any_directory(self):
        run = subprocess.run([sys.executable, policy.__file__, "--pusht-pairs", "--json"],
                             cwd=Path(__file__).parent, capture_output=True, text=True, check=True)
        report = json.loads(run.stdout)
        self.assertEqual(report["schema"], "pusht-pairs/v1")
        self.assertNotIn("hold", report)
        self.assertIs(report["python_frames"], False)
        self.assertEqual(report["outcomes"], dict(both=14, neither=36, julia_only=0, python_only=0))
        self.assertLess(report["max_overlap_error"], 1e-12)
        pairs = report["pairs"]
        self.assertEqual([e["seed"] for e in pairs], list(range(100000, 100050)))
        self.assertEqual(sum(len(e["julia"]["overlaps"]) for e in pairs), 13420)
        self.assertTrue(all(set(e["python"]) == {"steps", "success", "score"} for e in pairs))
        self.assertTrue(all(e["step_delta"] == 0 for e in pairs))
        worst = max(pairs, key=lambda e: abs(e["score_delta"]))
        self.assertEqual(worst["seed"], 100039)
        self.assertAlmostEqual(worst["score_delta"], -.026254160781079894)
        self.assertEqual(pairs[30]["julia"]["peak_step"], 236)
        self.assertEqual(pairs[43]["julia"]["peak_step"], 1)  # ties use the earliest frame

    def test_pusht_hold_cli_uses_only_recorded_steps(self):
        run = subprocess.run([sys.executable, policy.__file__, "--pusht-pairs", "--hold-steps", "10", "--json"],
                             cwd=Path(__file__).parent, capture_output=True, text=True, check=True)
        data = json.loads(run.stdout)
        h = data["hold"]
        self.assertEqual((h["threshold"], h["steps"], h["reached"], h["early_stops"]), (.9, 10, 36, 14))
        self.assertEqual(h["groups"], dict(tail=6, earlier=12, brief=18, missed=14, short=0))
        for row, pair in zip(h["episodes"], data["pairs"], strict=True):
            self.assertEqual(row["seed"], pair["seed"])
            self.assertEqual(row["early_stop"], pair["julia"]["steps"] < 300)
            self.assertEqual(policy.pusht_hold(pair["julia"]["overlaps"], .95, 1)["first_hit"],
                             pair["julia"]["steps"] if pair["julia"]["success"] else None)
        stopped = h["episodes"][3]  # originally successful, seven observed frames over 90%
        self.assertTrue(stopped["early_stop"])
        self.assertEqual((stopped["first_hit"], stopped["first_hold"], stopped["tail"]), (44, None, 7))
        self.assertEqual(h["episodes"][15],
                         dict(seed=100015, early_stop=True, first_hit=102, first_hold=209,
                              longest=36, tail=2, best_start=222, best_floor=.9260120819267914,
                              last_floor=.8903095345916171, group="earlier"))
        self.assertEqual(h["episodes"][43]["best_start"], 1)  # tied zero minima

    def test_pusht_hold_windows_against_enumeration(self):
        # Include exact ties, a one-ULP crossing, disjoint runs and incomplete windows.
        for trace in product((0., .9, math.nextafter(.9, 1)), repeat=5):
            flags = [x > .9 for x in trace]
            longest = max((len(list(run)) for yes, run in groupby(flags) if yes), default=0)
            tail = flags[::-1].index(False) if False in flags else len(flags)
            for k in range(1, 7):
                floors = [min(trace[i:i+k]) for i in range(len(trace)-k+1)]
                first = next((i+k for i, x in enumerate(floors) if x > .9), None)
                result = policy.pusht_hold(trace, .9, k)
                self.assertEqual(result["first_hit"], flags.index(True)+1 if any(flags) else None)
                self.assertEqual(result["first_hold"], first)
                self.assertEqual(result["longest"], longest)
                self.assertEqual(result["tail"], tail)
                self.assertEqual(result["best_start"], floors.index(max(floors))+1 if floors else None)
                self.assertEqual(result["best_floor"], max(floors, default=None))
                self.assertEqual(result["last_floor"], floors[-1] if floors else None)
                self.assertEqual(result["group"], "short" if not floors else "tail" if floors[-1] > .9
                                 else "earlier" if first else "brief" if any(flags) else "missed")

    def test_pusht_hold_strict_bounds_and_termination(self):
        for threshold, steps in ((-1, 5), (1.1, 1), (math.nan, 3), (False, 5),
                                 (1, 0), (1, 2.), (1, True), (0, 301)):
            with self.subTest(threshold=threshold, steps=steps), self.assertRaises(ValueError):
                policy.pusht_hold([0.], threshold, steps)
        with self.assertRaisesRegex(ValueError, "--pusht-pairs"):
            policy.pusht(Path("missing"), overlap=.5)
        self.assertEqual(policy.pusht_hold([1.], 1., 1)["group"], "missed")
        self.assertEqual(policy.pusht_hold([.1]*300, 0, 300)["first_hold"], 300)
        result = policy.pusht(policy.ROOT/"pusht/results", pairs=True, overlap=.95)
        self.assertEqual(result["hold"]["groups"], dict(tail=0, earlier=0, brief=14, missed=36, short=0))
        self.assertEqual(result["outcomes"], dict(both=14, neither=36, julia_only=0, python_only=0))

    def test_pusht_geometry_and_strict_threshold(self):
        pi = math.pi
        self.assertAlmostEqual(policy.pusht_overlap(256, 256, pi/4), 1.)
        self.assertEqual(policy.pusht_overlap(0, 0, 0), 0.)
        # Translation along the local x axis loses 2.625 * 120 square units.
        shift = 2.625 / math.sqrt(2)
        pose = [0, 0, 256+shift, 256+shift, pi/4]
        self.assertAlmostEqual(policy.pusht_overlap(*pose[2:]), .95)
        row = dict(seed=2, steps=300, best=.95, score=1., success=False)
        trace = dict(row, poses=[[0, 0, 256, 256, pi/4]] + [pose]*300,
                     targets=[[0, 0]]*300, overlaps=[.95]*300)
        ref = dict(steps=300, success=False, score=1.)
        pair = policy.pusht_pair(trace, row, ref, 2)
        self.assertFalse(pair["julia"]["success"])
        self.assertEqual(pair["julia"]["peak_step"], 1)
        trace["overlaps"][0] = .951
        with self.assertRaisesRegex(ValueError, "termination"):
            policy.pusht_pair(trace, row, ref, 2)

    def test_pusht_detects_tampering_outside_peak(self):
        directory = policy.ROOT/"pusht/results"
        with policy.ZipFile(directory/"trajectories.zip") as archive:
            trace = json.loads(archive.read("100003.json"))
        ref = policy.read(directory/"python.json")[3]
        for key, value, error in (("poses", [0]*5, "step 49"), ("overlaps", .1, "step 49"),
                                  ("targets", [False, 0], "targets"), ("overlaps", False, "coverage")):
            changed = deepcopy(trace)
            changed[key][-2] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                policy.pusht_pair(changed, trace, ref, 100003)

    def test_pusht_python_summary_bounds(self):
        for field, value in (("score", True), ("score", float("nan")), ("score", 1.1),
                             ("steps", 299), ("steps", 300.), ("success", True), ("success", 0)):
            with self.subTest(field=field), self.mutated("python.json", lambda d: d[0].update({field: value})), \
                    self.assertRaisesRegex(ValueError, "100000 invalid Python"):
                policy.pusht(policy.ROOT/"pusht/results")

    def test_pusht_disagreements_paired_by_seed(self):
        directory = policy.ROOT/"pusht/results"
        refs = policy.read(directory/"python.json")
        refs[0].update(steps=22, score=1., success=True)
        refs[3].update(steps=300, score=1., success=False)
        summary = policy.read(directory/"comparison.json")
        increase = 1. - .9463665680364836
        summary["python_mean"] += increase / 50
        summary["mean_absolute_difference"] += increase / 50
        summary["max_absolute_difference"] = 1. - .9452868694226725
        summary["different_outcomes"] = [100000, 100003]
        with patch.object(policy, "read", side_effect=[policy.read(directory/"evaluation.json"),
                                                      refs[::-1], summary]):
            report = policy.pusht(directory, pairs=True)
        self.assertEqual(report["outcomes"], dict(both=13, neither=35, julia_only=1, python_only=1))
        self.assertEqual(report["pairs"][0]["outcome"], "python_only")
        self.assertEqual(report["pairs"][0]["step_delta"], 278)
        self.assertEqual(report["pairs"][3]["outcome"], "julia_only")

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

    def test_act_deadlines_count_current_grip_not_any_previous_streak(self):
        steps = policy.contact_steps([[1, 0, False], [90, 4, False], [95, 4, True],
                                      [105, 4, False], [295, 4, True]], "pair")
        self.assertEqual(len(steps), 300)
        self.assertFalse(policy.at_deadline(steps, 89)["success"])
        self.assertEqual(policy.at_deadline(steps, 90)["first_success"], 90)
        self.assertFalse(policy.at_deadline(steps, 103)["left_hold"])
        self.assertTrue(policy.at_deadline(steps, 104)["left_hold"])
        self.assertEqual(policy.at_deadline(steps, 105)["hold_steps"], 0)
        self.assertEqual(policy.at_deadline(steps, 300)["hold_steps"], 6)
        self.assertFalse(policy.at_deadline(steps, 300)["left_hold"])
        for invalid in (0, 301, True, 1.0):
            with self.assertRaisesRegex(ValueError, "deadline"):
                policy.at_deadline(steps, invalid)

    def test_reject_invalid_contact_transitions(self):
        for bad in ([], [[2, 0, False]], [[1, 0, 0]], [[1, 2, True]], [[1, 5, False]],
                    [[True, 0, False]], [[1, 0, False], [1, 1, False]],
                    [[1, 0, False], [2, 0, False]], [[1, 0, False], [301, 3, False]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                policy.contact_steps(bad, "test")

    def test_recovery_reference_and_transfer_phases(self):
        events = policy.read(policy.ACT_EVENTS)
        events["episodes"].reverse()
        self.assertEqual(policy.recovery(events)["success"], {"gained": 39, "lost": 0})
        for mode, deadlines in {
            "once": {270: (11, 10, 0, 0), 300: (11, 4, 4, 0)},
            "reobserve": {270: (0, 0, 0, 0), 271: (50, 50, 0, 0), 278: (50, 50, 50, 0),
                          286: (50, 50, 50, 0), 287: (50, 50, 50, 50)}
        }.items():
            for deadline, expected in deadlines.items():
                rows = [policy.at_deadline(policy.contact_steps(r[mode], mode), deadline)
                        for r in events["episodes"]]
                self.assertEqual((sum(r["success"] for r in rows), sum(r["score_now"] == 4 for r in rows),
                                  sum(r["hold_steps"] > 0 for r in rows), sum(r["left_hold"] for r in rows)),
                                 expected)

    def test_recovery_rejects_protocol_and_summary_mismatches(self):
        for change in (lambda r: r["episodes"].pop(), lambda r: r["episodes"][0].update(first_change=30),
                       lambda r: r["episodes"][2].update(replanned=False),
                       lambda r: r["episodes"][1].update(offset=[.03, 0]),
                       lambda r: r["episodes"][1]["once"][0].__setitem__(1, 2),
                       lambda r: r["summary"]["success"].update(lost=1),
                       lambda r: r["summary"].update(policy_sha256="other")):
            report = policy.read(policy.ACT_EVENTS)
            change(report)
            with self.assertRaises(ValueError):
                policy.recovery(report)

    def test_external_replay_checks_transient_grips_against_reference(self):
        reference = policy.read(policy.ACT_EVENTS)
        external = deepcopy(reference)
        external["episodes"].reverse()
        policy.recovery(external, reference=reference)
        item = next(row for row in external["episodes"] if row["seed"] == 8018)
        item["once"][item["once"].index([290, 4, True])][2] = False
        # End-of-run results alone cannot distinguish this six-step event.
        self.assertEqual(policy.recovery(external), reference["summary"])
        with self.assertRaisesRegex(ValueError, "8018 once replay events differ"):
            policy.recovery(external, reference=reference)
        item["first_change"] = None
        item["replanned"] = False
        with self.assertRaisesRegex(ValueError, "event prefix"):
            policy.recovery(external)

    def test_recovery_ties_control_changes_and_scores_to_the_matching_trace(self):
        pair = policy.read(policy.ACT_EVENTS)["episodes"][0]
        expanded = {m: policy.contact_steps(pair[m], m) for m in policy.ACT_MODES}
        record = dict(seed=8000, after_step=30, offset=[-.03, 0], replanned=True)
        frames = {}
        for mode in policy.ACT_MODES:
            record[mode] = dict(seed=8000, **policy.at_deadline(expanded[mode], 300))
            track = [[0.] * 38 for _ in range(301)]
            for i, frame in enumerate(track):
                frame[16] = .15 if i<=30 else .12
                frame[18] = .2
                if i:
                    frame[-1] = expanded[mode][i-1][0]
            frames[mode] = track
        frames["reobserve"][31][23] = 1.
        policy.check_recovery_pair(pair, record, frames, expanded)
        for i, slot, message in [(30, 12, "prefix"), (31, 23, "first_change"), (31, 16, "displacement"),
                                 (271, -1, "score"), (280, 18, "grip height")]:
            modified = deepcopy(frames)
            modified["reobserve"][i][slot] = .01 if slot != 23 else 0.
            with self.subTest(i=i), self.assertRaisesRegex(ValueError, message):
                policy.check_recovery_pair(pair, record, modified, expanded)

    def test_rise_parameters_must_match_the_trained_source(self):
        for change in (lambda d: d[1].pop(), lambda d: d[0].reverse()):
            with self.mutated("rise.json", change), self.assertRaisesRegex(ValueError, "TD rise"):
                policy.walker(policy.ROOT/"tdmpc2/results/scratch")

    def test_walker_pairs_cli_and_split_counts(self):
        run = subprocess.run([sys.executable, policy.__file__, "--walker-pairs", "--min-speed", "1.25", "--json"],
                             cwd=Path(__file__).parent, capture_output=True, text=True, check=True)
        result = json.loads(run.stdout)
        self.assertEqual(result["schema"], "walker-pairs/v1")
        self.assertEqual(result["min_speed_m_s"], 1.25)
        self.assertEqual(result["selected_updates"], 500)
        self.assertEqual([r["seed"] for r in result["pairs"]], list(policy.scratch.SPLITS["both"]))
        for split, count, reversals, gap in (("primary", 11, [3, 515], -3.2687359382201464),
                                             ("fresh", 41, [610, 652, 653, 682], -3.6220243796185114)):
            summary = result["splits"][split]
            n = len(policy.scratch.SPLITS[split])
            self.assertEqual(summary["reversal_seeds"], reversals)
            self.assertEqual(summary["faster_td"], 0)
            self.assertAlmostEqual(summary["mean_score_delta"], gap)
            self.assertEqual((summary["both"], summary["ppo_only"], summary["td_only"], summary["neither"]),
                             (count, n-count, 0, 0))
            for row in [p for p in result["pairs"] if p["split"] == split]:
                self.assertEqual(row["reversal"], row["seed"] in reversals)
                self.assertEqual(row["score_delta"], row["td"]["score"] - row["ppo"]["score"])
                self.assertLess(row["speed_delta_m_s"], 0)
                self.assertTrue(row["ppo"]["walk_success"] and row["td"]["walk_success"])

    def test_walker_pairs_align_by_seed(self):
        directory = policy.ROOT/"tdmpc2/results/scratch"
        baseline = policy.walker(directory, pairs=True)
        def shuffle(data):
            if "td" in data["groups"]:
                data["episodes"].reverse()
        with self.mutated("fresh.json", shuffle):
            self.assertEqual(policy.walker(directory, pairs=True), baseline)
        for split in ("primary", "fresh"):
            self.assertEqual(baseline["splits"][split]["both"], len(policy.scratch.SPLITS[split]))

    def test_walker_pair_thresholds_and_exact_ties(self):
        row = dict.fromkeys(policy.WALKER_FIELDS, 0)
        row.update(walk_success=True, score=903., speed_m_s=1.25, tail_speed_m_s=1.25)
        samples = [policy.walker_pair("fresh", 601+i, row, other) for i, other in enumerate((
            dict(row), dict(row, speed_m_s=1.18, score=904.), dict(row, tail_speed_m_s=1.24),
            dict(row, walk_success=False), dict(row, speed_m_s=1.26, score=902.)))]
        summary = policy.walker_comparison(samples, 1.25)
        self.assertEqual(summary["reversal_seeds"], [602, 605])
        self.assertEqual((summary["both"], summary["ppo_only"]), (2, 3))
        self.assertEqual(summary["median_score_delta"], 0)
        self.assertEqual(policy.walker_comparison(samples, math.nextafter(1.25, 2))["neither"], 5)

    def test_walker_rejects_invalid_limits_and_fields(self):
        for value in (.49, math.inf, math.nan, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "minimum speed"):
                policy.walker(Path("missing"), pairs=True, min_speed=value)
        for field, value in (("tail_speed_m_s", True), ("score", 1001), ("lead_changes", 53.5)):
            with self.mutated("primary.json", lambda d: d["episodes"][0].update({field:value})), \
                    self.assertRaisesRegex(ValueError, "invalid walker metrics"):
                policy.walker(policy.ROOT/"tdmpc2/results/scratch", pairs=True)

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
