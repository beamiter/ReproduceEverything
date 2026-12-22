"""Fast tests for the offline scorer. No GPU or release checkout is required."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from assets import TORCH_MODEL, XM_MANIFEST
from environment import launch_load
from evaluate import blink_batches, limit_cpus
from quality import COLUMNS, select_checkpoint, stats, verify_quality
from report import digest, expected_networks, held, release_schedule, torch_layout, validate_lux
from sources import RELEASES
from study import (aggregate, crossing, describe, dip_clips, extract, nabla_crossings, save, simulation_warnings,
                   stable_zero, trial_name, verify_results)


def points(scores):
    return [dict(iteration=i * 100, seconds=i * 2.0, score=x, failures=0)
            for i, x in enumerate(scores, 1)]


def meets(r):
    return r["score"] >= 0.82 and r["failures"] == 0


def audit(method):
    keys = "affine_bf16 vjp_bf16 elu elu_vjp silu silu_vjp"
    return dict(backend="gpu", networks=dict.fromkeys(expected_networks(method), 1),
                lowerings=dict.fromkeys(keys.split(), 1))


class ScoreTests(unittest.TestCase):
    def test_sample_sd_avoids_double_rounding(self):
        # sqrt(133/3) rounded once at the end, as in statistics on 3.11+.
        self.assertEqual(describe([0, 1, 12])["sample_sd"], 6.6583281184793925)
        self.assertIsNone(describe([None, 4])["sample_sd"])

    def test_single_gpu_load_is_optional(self):
        with patch("environment.subprocess.check_output", side_effect=["1024, 47\n", "80\n100\n"]):
            load = launch_load()
            self.assertEqual(load["compute_processes"], 2)
            self.assertEqual(load["compute_mib"], 180)
            self.assertEqual(load["gpu_utilization_pct"], 47)
        for answer in (FileNotFoundError(), ["[N/A], 0\n"], ["123, 5\n222, 10\n"]):
            with patch("environment.subprocess.check_output", side_effect=answer):
                self.assertNotIn("compute_processes", launch_load())

    def test_distinguish_solver_limit_from_skipped_constraints(self):
        counts = simulation_warnings("nefc overflow\nLux graph lowerings {}\n"
                                     "solver iterations limit reached - please increase iterations beyond 100\n"
                                     "To disable the print warning: m.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS\n")
        self.assertEqual(counts, dict(constraint_warnings=1, train_constraint_warnings=1, eval_constraint_warnings=0,
                                      train_solver_warnings=0, eval_solver_warnings=1))

    def test_evaluation_compiler_parallelism(self):
        with patch("evaluate.os.sched_getaffinity", return_value={6, 2, 4}, create=True), \
             patch("evaluate.os.sched_setaffinity", create=True) as use:
            self.assertIsNone(limit_cpus({}))
            with self.assertRaisesRegex(ValueError, "positive"):
                limit_cpus({"MIMIC_EVAL_CPUS": "0"})
            use.assert_not_called()
            self.assertEqual(limit_cpus({"MIMIC_EVAL_CPUS": "2"}), [2, 4])
            use.assert_called_once_with(0, [2, 4])

    def test_training_evidence(self):
        for m in ("blinkmimic", "xmimic", "xmimic2", "instanttrack", "xsoma", "xsoma2", "nablamimic"):
            record = audit(m)
            validate_lux(m, record)
            with self.assertRaisesRegex(ValueError, "GPU"):
                validate_lux(m, dict(record, backend="cpu"))
            with self.assertRaisesRegex(ValueError, "networks"):
                validate_lux(m, dict(record, networks={"1x1": 4}))
            record["lowerings"]["vjp_bf16"] = 0
            with self.assertRaisesRegex(ValueError, "VJP"):
                validate_lux(m, record)

    def test_torch_release_groups(self):
        saved = list(range(100, 3600, 100))
        instant = torch_layout("instanttrack", saved)
        self.assertEqual(instant[2600], saved[:26])
        self.assertEqual(instant[2700], saved[26:])
        blink = torch_layout("blinkmimic", saved)
        self.assertEqual(blink[900], saved[:9])
        self.assertEqual(blink[1000], saved[9:])
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "args.json").write_text("{}")
            for it in saved:
                (root / f"ckpt_{it:06}.pt").write_text(str(it))
            calls = []

            def fake_eval(program, run_dir, part, group, size, reps, count):
                self.assertEqual((program, run_dir, group, reps, count),
                                 ("tools/eval_batch.py", "--run_dir", "--group", "--reps", "4"))
                calls.append((part.name, int(size)))
                rows = ["iteration"]
                for p in sorted(part.glob("ckpt_*.pt")):
                    self.assertTrue(p.is_symlink())
                    rows.append(p.read_text())
                    (part / (p.stem + "_eval_r4.json")).write_text(p.read_text())
                (part / "eval_r4.csv").write_text("\n".join(rows) + "\n")

            blink_batches(root, fake_eval)
            self.assertEqual(calls, [("eval_early", 9), ("eval_main", 26)])
            self.assertEqual((root / "eval_r4.csv").read_text().splitlines(), ["iteration", *map(str, saved)])
            self.assertEqual(len(list(root.glob("ckpt_*_eval_r4.json"))), 35)

    def test_instant_main_grid(self):
        def main_schedule(clock, minutes):
            return release_schedule(clock, minutes, 100000, 2000, 180)

        clock = [i * .1 for i in range(1, 18002)]
        # At iteration 18,000 the wall and iteration clocks coincide.
        self.assertEqual(main_schedule(clock[:-1], 30),
                         sorted(set(range(1800, 18001, 1800)) | set(range(2000, 18001, 2000))))
        with self.assertRaisesRegex(ValueError, "budget"):
            main_schedule(clock, 30)
        self.assertEqual(main_schedule([2, 179, 180.2, 181, 299, 300.1], 5), [3, 6])
        with self.assertRaisesRegex(ValueError, "clock"):
            main_schedule([1, 1, 301], 5)
        layout = torch_layout("instanttrack", list(range(100, 2300, 100)), replicas=1)
        self.assertEqual(layout[800], list(range(100, 900, 100)))
        self.assertEqual(layout[900], list(range(900, 1700, 100)))

    def test_release_clock_and_fine_grid(self):
        clock = [12 + i * .1 for i in range(1, 3481)]
        self.assertEqual(release_schedule(clock, 6, 100000, 100), [*range(100, 3401, 100), 3480])
        self.assertEqual(release_schedule(clock[:350], 0, 350, 100), [100, 200, 300, 350])
        self.assertEqual(release_schedule(clock[:300], 0, 300, 100), [100, 200, 300])
        self.assertEqual(release_schedule([75.0], .5, 100000, 2000, 180), [1])
        with self.assertRaisesRegex(ValueError, "budget"):
            release_schedule(clock[:-1], 6, 100000, 100)
        with self.assertRaisesRegex(ValueError, "budget"):
            release_schedule(clock, 0, 3500, 100)

    def test_release_times_and_off_grid_checkpoint(self):
        curve = points([.81, .85, .86, .87, .89])
        for row, seconds in zip(curve, [180., 185., 260., 349., 360.03]):
            row["seconds"] = seconds
        curve[-1]["iteration"] = 466
        method = "blinkmimic"
        trial = dict(method=method, protocol="fine", replicas=4, seed=0, clips=40,
                     curve=curve, checkpoints=len(curve), **audit(method), **held(curve, meets, 100),
                     held_six=None, first_return=curve[1], train_s=360.03, iterations=466, evaluation_sha256="ok",
                     checkpoint_minutes=0, compile_s=110, first_update_s=110.4, includes_compile=True)
        result, = aggregate([trial])
        self.assertEqual(result["at_3.1min"]["score"]["mean"], .85)
        self.assertEqual(result["at_4.5min"]["score"]["mean"], .86)
        self.assertEqual(result["at_7.8min"]["score"]["mean"], .89)
        with self.assertRaisesRegex(ValueError, "compilation"):
            aggregate([dict(trial, compile_s=120)])
        with self.assertRaisesRegex(ValueError, "final"):
            aggregate([dict(trial, iterations=470)])
        with self.assertRaisesRegex(ValueError, "fine grid"):
            incomplete = deepcopy(trial)
            incomplete["curve"][1]["iteration"] = 201
            aggregate([incomplete])
        main = dict(trial, method="instanttrack", protocol="main", replicas=1, checkpoint_minutes=3,
                    budget_minutes=30, **audit("instanttrack"))
        main["curve"] = deepcopy(curve)
        main["curve"][-1]["seconds"] = main["train_s"] = 1800.01
        main["last"] = main["curve"][-1]
        result, = aggregate([main])
        self.assertEqual(result["at_30min"]["score"]["mean"], .87)
        self.assertEqual(result["last_score"]["mean"], .89)

    def test_target_is_the_first_checkpoint_in_a_run(self):
        rows = points([.82, .9, .9, .89, .9, .89, .87, .88])
        rows[3]["failures"] = .25
        out = held(rows, meets, 100)
        self.assertEqual(out["held_from"]["iteration"], 100)
        self.assertEqual(out["later_dips"], 1)
        self.assertEqual(out["sustained_from"]["iteration"], 500)
        self.assertIsNone(held(rows, meets, 100, count=6)["held_from"])

    def test_post_hold_motions(self):
        curve = points([.9, .9, .9, .86, .81])
        curve[3]["failures"] = .25
        trial = dict(method="xmimic", seed=0, clips=40, replicas=4, checkpoints=len(curve),
                     evaluation_sha256="ok", curve=curve, **audit("xmimic"), **held(curve, meets, 100),
                     first_return=curve[0], held_six=None)
        with TemporaryDirectory() as d:
            path = Path(d) / "raw.csv"
            path.write_text("iteration,failed\n400,jump\n500,\n")
            trial["dips"] = dip_clips(trial, path)
        self.assertEqual(trial["dips"], [dict(iteration=400, failed=["jump"]), dict(iteration=500, failed=[])])
        self.assertEqual(aggregate([trial])[0]["later_dips"], 2)
        trial["dips"][0]["failed"].append("turn")
        with self.assertRaisesRegex(ValueError, "failed motion"):
            aggregate([trial])

    def test_nabla_interpolation_and_falls(self):
        rows = points([.5, .75, .5, 1.])
        rows[1].update(seconds=3.)
        self.assertEqual(crossing(rows, .625), (2.5, 150.))
        self.assertEqual(crossing(rows, .75), (3., 200))
        self.assertEqual(crossing(rows, .25), (2., 100))
        self.assertIsNone(crossing(rows, 1.1))
        levels = nabla_crossings([dict(curve=rows, seed=0), dict(curve=rows[:2], seed=1)])
        self.assertEqual(levels["0.875"]["misses"], [1])
        self.assertEqual(levels["0.875"]["minutes"]["mean"], 7.5 / 60)
        self.assertEqual(levels["0.875"]["updates"]["mean"], 375)
        rows[2]["failures"] = 1
        self.assertEqual(stable_zero(rows), 8.)
        rows[-1]["failures"] = 1
        self.assertIsNone(stable_zero(rows))

    def test_early_failure_and_missing_grid_point(self):
        rows = points([.9] * 4)
        rows[0]["failures"] = .25
        rows[-1]["iteration"] = 350
        self.assertIsNone(held(rows, meets, 100)["held_from"])
        self.assertEqual(held(rows, meets)["held_from"]["iteration"], 200)
        rows[-1]["iteration"] = 500
        self.assertIsNone(held(rows, meets, 100)["held_from"])

    def test_malformed_results(self):
        for rows in ([], points([.9, float("nan"), .9]), points([.9] * 3)[::-1]):
            with self.assertRaises(ValueError):
                held(rows, meets)
        self.assertIsNone(held(points([.9] * 2), meets)["held_from"])

    def test_separate_campaigns(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for campaign in ("fine", "long"):
                run = root / campaign / "xsoma2-s0"
                self.assertEqual(trial_name(run, root), (campaign + "--xsoma2-s0", campaign + "/xsoma2-s0"))
                self.assertEqual(trial_name(run), ("xsoma2-s0", "xsoma2-s0"))
            with self.assertRaises(ValueError):
                trial_name(root.parent / "different", root)

    def test_deployment_pair_uses_the_same_inputs_and_device(self):
        curve = points([.83])
        t = dict(run="run0", method="xmimic", seed=0, clips=40, replicas=4, checkpoints=1,
                 curve=curve, **audit("xmimic"), **held(curve, meets, 100), evaluation_sha256="eval",
                 first_return=curve[0], held_six=None, last_weights_sha256="final")
        timing = dict(method=t["method"], backend="gpu", device="test GPU", platform="cuda",
                      reference_backend="cpu", checkpoint_sha256="final", arrays_sha256="a"*64,
                      policy_sha256="b"*64, source_sha256="c"*64, relative_l2=.001,
                      relative_max=.002, cpu_relative_l2=.001, calls=100, cpu_calls=15, blas_threads=1,
                      julia_threads=1, p10_ms=.1, median_ms=.2, p90_ms=.3, cpu_median_ms=1., cpu_to_gpu_ratio=5.)
        with TemporaryDirectory() as d:
            root = Path(d)
            t["inference"] = dict(timing, batch=512)
            self.assertEqual(save(root, [t]), verify_results(root))
            with self.assertRaisesRegex(ValueError, "Missing Julia"):
                verify_results(root, inference=True)
            t["single"] = dict(timing, batch=1)
            self.assertEqual(save(root, [t]), verify_results(root, inference=True))
            for key, value in (("device", "other"), ("arrays_sha256", "f"*64), ("calls", 0), ("platform", "cpu")):
                single = dict(t["single"], **{key: value})
                save(root, [dict(t, single=single)])
                with self.assertRaisesRegex(ValueError, "run0"):
                    verify_results(root, inference=True)
            with self.assertRaisesRegex(ValueError, "Incorrect Julia"):
                aggregate([dict(t, single=dict(t["single"], relative_l2=.01))])

    def test_measurement_and_evaluator_hashes_are_distinct(self):
        with TemporaryDirectory() as d:
            run = Path(d)
            for name in ("evaluation.json", "lux.json", "ckpt_000100.npz", "eval_jax_r4.csv"):
                (run / name).write_text("{}" if name.endswith(".json") else name)
            curve = points([.83])
            summary = dict(method="xmimic", seed=0, clips=40, replicas=4, checkpoints=1,
                           curve=curve, **audit("xmimic"), **held(curve, meets, 100),
                           first_return=curve[0], held_six=None, lux_sha256=digest(run / "lux.json"),
                           evaluation_sha256=digest(run / "eval_jax_r4.csv"),
                           last_weights_sha256=digest(run / "ckpt_000100.npz"))
            (run / "summary.json").write_text(json.dumps(summary))
            trial = extract(run)
            self.assertEqual(trial["evaluation_sha256"], digest(run / "eval_jax_r4.csv"))
            self.assertEqual(trial["evaluation_manifest_sha256"], digest(run / "evaluation.json"))
            (run / "eval_jax_r4.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "evaluation hash"):
                extract(run)

    def test_velocity_sustained_clock(self):
        def trial(seed, scores):
            curve = [dict(iteration=i * 25, seconds=i * 5, steps=i * 100, linear=x, angular=.8, success=.99)
                     for i, x in enumerate(scores, 1)]
            return dict(method="xsoma2", seed=seed, episodes_per_checkpoint=2048, episode_seconds=20,
                        evaluation_sha256=str(seed), checkpoints=len(curve), pre_runtime_s=.75,
                        curve=curve, **audit("xsoma2"), **held(curve, lambda r: r["linear"] >= .95))

        scores = [.95, .99, .98, .93, .97, .99, .96]
        stats, = aggregate([trial(0, scores), trial(1, scores[:-1])])
        self.assertEqual(stats["held_from_s"]["n"], 2)
        self.assertEqual(stats["sustained_from_s"]["n"], 1)
        self.assertEqual(stats["sustained_misses"], [1])
        self.assertEqual(stats["sustained_env_steps"]["mean"], 500)
        self.assertEqual(stats["sustained_plus_pre_s"]["mean"], 25.75)
        self.assertEqual(stats["min_success_after_15s"]["min"], .99)

    def test_tracking_quality_uses_the_scored_policy(self):
        m = "instanttrack"
        curve = points([.9] * 3)
        t = dict(run="batch--run0", directory="batch/run0", method=m, seed=0,
                 last=curve[-1], curve=curve, last_weights_sha256="final")
        row = dict(run="run0", seed=0, point="last", iteration=300, seconds=6., weights_sha256="final", torch_sha256="pt",
                   metrics=dict.fromkeys(COLUMNS, 0))
        data = dict(method=m, evaluator=dict(RELEASES[m], name=m), clips=40, replicas=1, rows=[row],
                    assets=dict(clips_and_meshes=XM_MANIFEST, model=TORCH_MODEL), by_point=stats([row]),
                    requested_trials=[dict(run="run0", seed=0)], requested_points=["last"])
        verify_quality(data, [t])
        exports = {t["run"] + ".json": [dict(iteration=300, weights_sha256="final", torch_sha256="pt")]}
        verify_quality(data, [t], exports)
        exports[t["run"] + ".json"][0]["torch_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "different weights"):
            verify_quality(data, [t], exports)
        self.assertIsNone(select_checkpoint(t, "0.01min"))
        self.assertEqual(select_checkpoint(t, "0.075min"), curve[1])
        self.assertEqual(select_checkpoint(t, "100"), curve[0])
        self.assertEqual(select_checkpoint(t, "0.1min"), t["last"])
        with self.assertRaisesRegex(ValueError, "budget"):
            select_checkpoint(t, "nanmin")
        incorrect = [dict(row, point="0.075min")]
        with self.assertRaisesRegex(ValueError, "iteration"):
            verify_quality(dict(data, rows=incorrect, by_point=stats(incorrect), requested_points=["0.075min"]), [t])
        with self.assertRaisesRegex(ValueError, "final weights"):
            verify_quality(data, [dict(t, last_weights_sha256="other")])
        with self.assertRaisesRegex(ValueError, "matching evaluated"):
            verify_quality(data, [dict(t, seed=1)])
        with self.assertRaisesRegex(ValueError, "wrong|Wrong"):
            verify_quality(dict(data, by_point={}), [t])
        with self.assertRaisesRegex(ValueError, "missing seed"):
            stats([row, dict(row, point="200", seed=1)])

    def test_missing_seeds_do_not_look_like_fast_times(self):
        def seed(n, score, capacity=256):
            curve = points([score] * 6)
            return dict(method="xmimic", seed=n, clips=40, replicas=4, training_njmax=capacity,
                        evaluation_sha256=str(n), checkpoints=len(curve), curve=curve,
                        **audit("xmimic"),
                        first_return=curve[0] if score >= .82 else None,
                        held_six=held(curve, meets, 100, 6)["held_from"], **held(curve, meets, 100))

        success, missed = seed(0, .83), seed(1, .81)
        groups = aggregate([success, missed, seed(0, .9, 500)])
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["runs"], 2)
        self.assertEqual(groups[0]["misses"], [1])
        self.assertEqual(groups[0]["held_from_s"]["n"], 1)
        self.assertEqual(groups[0]["last_score"]["n"], 2)
        with TemporaryDirectory() as d:
            path = Path(d)
            trials = [dict(success, run="s0"), dict(missed, run="s1")]
            self.assertEqual(save(path, trials), verify_results(path))
            (path / "metrics.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "Study table"):
                verify_results(path)
            (path / "s1.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Changed trial"):
                verify_results(path)
        with self.assertRaisesRegex(ValueError, "Duplicate seeds"):
            aggregate([success, deepcopy(success)])
        success["held_from"] = success["curve"][-1]
        with self.assertRaisesRegex(ValueError, "Inconsistent held times"):
            aggregate([success])


if __name__ == "__main__":
    unittest.main()
