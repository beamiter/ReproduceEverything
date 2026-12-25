"""Regression checks for the optional full-clip and command profile reports."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from verify_mimic_runs import (audit, audit_commands, audit_controller, audit_nabla, audit_native,
                               audit_profile, audit_resets, audit_selection, sha)
from verify_refinements import summarize


def candidate(iteration, failed):
    rows = [dict(clip=1, start=1, steps=45, requested=45, failed=False, normalized_return=0.5),
            dict(clip=2, start=1, steps=105, requested=105, failed=failed,
                 normalized_return=1.0 if failed else 0.75)]
    return dict(iteration=iteration, evaluations=rows, completed=1 if failed else 2,
                mean_completion=1, mean_return=0.75 if failed else 0.625, worst_return=0.5)


class NativeEngineTest(unittest.TestCase):
    def test_controller_is_independent_of_clip_balancing(self):
        legacy = dict(name="nablamimic", balance_clips=True)
        self.assertEqual(audit_controller(legacy), {})
        with self.assertRaises(ValueError):
            audit_controller(legacy, True)
        balanced = dict(legacy, controller="g1_balance")
        self.assertEqual(audit_controller(balanced, True), {"controller": "g1_balance"})
        for invalid in (dict(balanced, name="xmimic"), dict(balanced, controller="unknown"),
                        dict(balanced, controller=None)):
            with self.assertRaises(ValueError):
                audit_controller(invalid)

    def test_engine_and_gradient_must_match(self):
        solver = dict(bodies=30, joints=29, points=64, substeps=4, iterations=8,
                      friction=0.8, erp=0.2, cfm=0.002)
        data = dict(engine="native", gradient="discrete_adjoint", solver=solver)
        self.assertEqual(audit_native(data), data)
        for patch in (dict(engine="mujoco"), dict(gradient="finite_difference"), dict(solver=None)):
            with self.assertRaises(ValueError):
                audit_native(dict(data, **patch))
        for key, invalid in (("joints", 28), ("bodies", 29), ("points", 0), ("substeps", 0),
                             ("iterations", False), ("friction", -1), ("erp", 1.1), ("cfm", float("nan"))):
            with self.assertRaises(ValueError):
                audit_native(dict(data, solver=dict(solver, **{key: invalid})))


class NablaUpdateTest(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(objective="window", target_rms=0.002, exploration=0, seed=0, horizon=3, gamma=0.99)
        self.row = dict(collection=dict(transitions=16), gradient_rms=0.03, target_rms=0.002000001,
                        losses=[4.000002e-6, 3.9e-6, 3.5e-6, 3.2e-6], critic_loss=0,
                        window_return=0.2, reward_return=0.2, bootstrap_return=0)
        self.report = dict(name="nablamimic", nabla_update=self.cfg,
                           history=[deepcopy(self.row) for _ in range(3)])

    def test_window_and_bootstrap(self):
        summary = audit_nabla(self.report)
        self.assertEqual(summary["nabla_update"], self.cfg)
        self.assertEqual(summary["target_rms"], self.row["target_rms"])
        self.cfg.update(objective="bootstrap", exploration=0.1, seed=17)
        self.report["history"][1].update(window_return=0.90000004, bootstrap_return=0.7, critic_loss=0.2)
        self.assertEqual(audit_nabla(self.report)["nabla_update"]["objective"], "bootstrap")
        self.report["history"][1]["bootstrap_return"] = 0.6
        with self.assertRaises(ValueError):
            audit_nabla(self.report)

    def test_old_fixed_target_and_partial_reports(self):
        old = dict(self.row, target_rms=0.019999998, losses=[0.00039999996, 0.00038, 0.00037, 0.00035])
        del old["reward_return"], old["bootstrap_return"]
        legacy = dict(name="nablamimic", history=[old])
        self.assertEqual(audit_nabla(legacy), dict(target_rms=old["target_rms"], last_losses=old["losses"]))
        for patch in (dict(target_rms=0.002, losses=self.row["losses"]),
                      dict(bootstrap_return=0), dict(reward_return=0.2)):
            with self.assertRaises(ValueError):
                audit_nabla(dict(legacy, history=[dict(old, **patch)]))
        with self.assertRaises(ValueError):
            audit_nabla(dict(legacy, nabla_update=dict(self.cfg, target_rms=0.02)))

    def test_bad_update_settings(self):
        for key, bad in (("seed", [-1, 1.0, True, "1"]), ("horizon", [0, 3.0, True]),
                         ("objective", ["legacy", None]), ("gamma", [0, 1, True, float("nan")]),
                         ("exploration", [-0.01, False, float("inf")]),
                         ("target_rms", [0, -1, True, float("nan"), 0.02])):
            for value in bad:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    audit_nabla(dict(self.report, nabla_update=dict(self.cfg, **{key: value})))
        for key in self.cfg:
            cfg = self.cfg.copy()
            del cfg[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                audit_nabla(dict(self.report, nabla_update=cfg))
        with self.assertRaises(ValueError):
            audit_nabla(dict(self.report, nabla_update=None))

    def test_clip_end_sample_counts(self):
        row = self.report["history"][0]
        row["samples"] = 4
        audit_nabla(self.report)
        for invalid in (3, 13, 12.0):
            row["samples"] = invalid
            with self.assertRaises(ValueError):
                audit_nabla(self.report)
        self.cfg["objective"] = "bootstrap"
        row["samples"] = 12
        audit_nabla(self.report)
        row["samples"] = 11
        with self.assertRaises(ValueError):
            audit_nabla(self.report)

    def test_all_iterations_checked(self):
        for patch in (dict(window_return=0.21), dict(reward_return=False), dict(bootstrap_return=None),
                      dict(reward_return=0.1, bootstrap_return=0.1), dict(bootstrap_return=1e-9),
                      dict(gradient_rms=True), dict(critic_loss=-0.1), dict(target_rms=0.02),
                      dict(losses=[0, 0, 0, 0]), dict(losses=[4e-6, 1, float("inf"), 0]),
                      dict(losses=[4e-6, 0, 0]), dict(losses=[4e-6, 0, 0, -1])):
            report = deepcopy(self.report)
            report["history"][1].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                audit_nabla(report)

    def test_top_level_audit_only_accepts_nabla_settings_on_nablamimic(self):
        rows = [dict(steps=25, requested=25, failed=False)]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("nablamimic", "instanttrack", "xsoma"):
                folder = root / name
                folder.mkdir()
                (folder / "policy.jls").write_bytes(b"policy")
                data = dict(self.report, name=name, smoke=True, fps=60, updates=3, world_updates=0,
                            reload_matches=True, before=rows, prefix=rows, evaluations=rows)
                (folder / "report.json").write_text(json.dumps(data))
                if name == "nablamimic":
                    self.assertEqual(audit(root, name)["nabla_update"], self.cfg)
                else:
                    with self.assertRaisesRegex(ValueError, "unexpected NablaMimic"):
                        audit(root, name)

    def make_ema_run(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "nablamimic"
        self.folder.mkdir()
        for name in ("policy", "online", "best"):
            (self.folder / f"{name}.jls").write_text(name)
        prefix = [dict(clip=i, start=1, failed=False, steps=25, requested=25, normalized_return=0.5)
                  for i in (1, 2)]
        self.cfg["policy_ema"] = 0.95
        self.report.update(smoke=True, fps=60, updates=3, world_updates=0, reload_matches=True,
                           before=candidate(0, True)["evaluations"], prefix=prefix,
                           evaluations=candidate(3, False)["evaluations"],
                           online=dict(evaluations=candidate(3, True)["evaluations"],
                                       reload_matches=True, candidates=[]))

    def check_run(self, **patch):
        (self.folder / "report.json").write_text(json.dumps(dict(self.report, **patch)))
        return audit(self.folder.parent, "nablamimic")

    def test_online_comparison_requires_ema_and_reloaded_policy(self):
        self.make_ema_run()
        expected = dict(self.report["online"], checkpoint_sha256=sha(self.folder / "online.jls"))
        self.assertEqual(self.check_run()["online"], expected)
        for decay in (-0.1, 0, 1, False, "0.9", 1e-50, 0.9999999999):
            with self.subTest(decay=decay), self.assertRaises(ValueError):
                self.check_run(nabla_update=dict(self.cfg, policy_ema=decay))
        for patch in (dict(reload_matches=1), dict(candidates=[candidate(0, True)]),
                      dict(evaluations=[]), dict(evaluations=self.report["prefix"])):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.check_run(online=dict(self.report["online"], **patch))
        # A fall at step 10 of 45 cannot earn half the full-clip score.
        partial = deepcopy(self.report["online"])
        partial["evaluations"][0].update(failed=True, steps=10)
        with self.assertRaises(ValueError):
            self.check_run(online=partial)
        partial["evaluations"][0]["normalized_return"] = 0.2
        self.assertEqual(self.check_run(online=partial)["online"]["evaluations"], partial["evaluations"])
        (self.folder / "online.jls").unlink()
        with self.assertRaises(ValueError):
            self.check_run()
        del self.report["online"]
        with self.assertRaises(ValueError):
            self.check_run()
        del self.cfg["policy_ema"]
        self.assertNotIn("online", self.check_run())

    def test_online_comparison_pairs_the_selection_schedule(self):
        self.make_ema_run()
        averaged = [candidate(i, i < 2) for i in range(4)]
        selection = dict(every=1, source="training", clips=["a", "b"], candidates=averaged,
                         best_iteration=2, reload_matches=True)
        self.report["selection"] = selection
        online = self.report["online"]
        online["candidates"] = [candidate(i, True) for i in range(4)]
        self.assertEqual(self.check_run()["online"]["candidates"], online["candidates"])
        for i in (0, 1, 3):
            rows = deepcopy(online["candidates"])
            rows[i] = candidate(i, False)
            with self.subTest(iteration=i), self.assertRaises(ValueError):
                self.check_run(online=dict(online, candidates=rows))
        selection["source"] = "validation"
        for patch in (dict(iteration=3), dict(iteration=2.0), dict(mean_return=0.5),
                      dict(completed=2), dict(mean_completion=0.9)):
            rows = deepcopy(online["candidates"])
            rows[2].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.check_run(online=dict(online, candidates=rows))
        for patch in (dict(clip=True), dict(start=0), dict(normalized_return=None),
                      dict(steps=2, requested=2), dict(requested=3, failed=True)):
            rows = deepcopy(online["candidates"])
            rows[2]["evaluations"][0].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.check_run(online=dict(online, candidates=rows))
        online["candidates"].pop()
        with self.assertRaises(ValueError):
            self.check_run()

    def test_snapshot_schedule_and_both_policy_hashes(self):
        self.make_ema_run()
        for i in (1, 2):
            folder = self.folder / "snapshots" / str(i)
            folder.mkdir(parents=True)
            for name in ("online", "policy"):
                (folder / f"{name}.jls").write_text(f"{name}{i}")
        cfg = dict(every=1, iterations=[1, 2])
        snapshots = self.check_run(snapshots=cfg)["snapshots"]
        expected = dict(iteration=2, checkpoint_sha256=sha(folder / "policy.jls"),
                        online_sha256=sha(folder / "online.jls"))
        self.assertEqual(snapshots["checkpoints"][1], expected)
        self.assertEqual(self.check_run(snapshots=dict(every=3, iterations=[]))["snapshots"]["checkpoints"], [])
        for patch in (dict(every=0), dict(every=True), dict(iterations=[1.0, 2]),
                      dict(iterations=[1]), dict(iterations=[2, 1]), dict(iterations=[1, 2, 3])):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.check_run(snapshots=dict(cfg, **patch))
        (folder / "online.jls").write_bytes(b"")
        with self.assertRaises(ValueError):
            self.check_run(snapshots=cfg)
        del self.report["online"], self.cfg["policy_ema"]
        entry = self.check_run(snapshots=dict(every=2, iterations=[2]))["snapshots"]["checkpoints"][0]
        self.assertEqual(entry, dict(iteration=2, checkpoint_sha256=sha(folder / "policy.jls")))
        (folder / "policy.jls").unlink()
        with self.assertRaises(ValueError):
            self.check_run(snapshots=cfg)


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


class CurriculumTest(unittest.TestCase):
    def test_training_resets(self):
        rows = candidate(0, True)["evaluations"]
        # First clip has deficit 0.5, second has deficit 0 plus a final-step fall.
        entry = dict(iteration=0, evaluations=rows, difficulty=[0.5, 1], probabilities=[0.4, 0.6])
        cfg = dict(every=2, uniform_share=0.4, clips=["a", "b"], source="training", history=[entry])
        report = dict(curriculum=cfg, before=rows, balance_clips=True,
                      history=[dict(collection=dict(clip_resets=[1, 0], episodes=1))])
        self.assertEqual(audit_resets(report)["total_resets"], [1, 0])
        for patch in (dict(probabilities=[0.5, 0.5]), dict(difficulty=[0.5, 0]), dict(iteration=1)):
            with self.assertRaises(ValueError):
                audit_resets(dict(report, curriculum=dict(cfg, history=[dict(entry, **patch)])))
        with self.assertRaises(ValueError):
            audit_resets(dict(report, curriculum=dict(cfg, source="validation")))
        report["history"][0]["collection"]["episodes"] = 2
        with self.assertRaises(ValueError):
            audit_resets(report)

    def test_command_progress(self):
        cfg = dict(initial_scale=0.2, hold_steps=8, ramp_steps=24, stand_probability=0.2)
        info = dict(transitions=32, elapsed=16, standing=0, falls=0, switches=4, command_scale=0.73333335)
        row = dict(info=dict(info, elapsed=20, transitions=8, switches=0, command_scale=0.8666667),
                   update=dict(metrics=[dict(planned_switches=21)]))
        report = dict(smoke=True, curriculum=cfg, warmup=info, history=[row], horizon=48)
        self.assertEqual(audit_commands(report)["switches"], 4)
        for patch in (dict(standing=33), dict(elapsed=15), dict(command_scale=1), dict(switches=3)):
            with self.assertRaises(ValueError):
                audit_commands(dict(report, warmup=dict(info, **patch)))
        for n in (19, 25):
            row["update"]["metrics"][0]["planned_switches"] = n
            with self.assertRaises(ValueError):
                audit_commands(report)


class RefinementTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "input.jls"
        self.source.write_bytes(b"frozen")
        before, after = candidate(0, True), candidate(1, False)
        search = dict(generations=1, population=8, elites=2, sigma=0.025, limit=0.08)
        self.report = dict(clips=["a", "b"], before=before, after=after, method="distilled",
                           fps=60, seed=5, search=search, joints=["hip"], offset_rad=[0.03],
                           source_sha256=sha(self.source), reload_matches=True,
                           test=dict(clips=["c", "d"], before=after, after=before),
                           history=[dict(generation=1, completed=2, mean_return=0.625,
                                         best_sample_return=0.625, center_return=0.6, mean_sigma=0.02)])

    def save(self, name, **patch):
        directory = self.root / name
        directory.mkdir(exist_ok=True)
        checkpoint = directory / "policy.jls"
        checkpoint.write_bytes(name.encode())
        report = dict(self.report, checkpoint_sha256=sha(checkpoint), **patch)
        (directory / "report.json").write_text(json.dumps(report))
        return directory

    def test_order_and_test_regression(self):
        a, b = self.save("a"), self.save("b", seed=2)
        result = summarize(self.source, [a, b])
        self.assertEqual(result["seeds"], [2, 5])
        self.assertEqual(result["training"][1]["successes"], 2)
        self.assertEqual(result["test"][1]["successes"], 0)
        for bad in (dict(seed=5), dict(seed=3, test=None), dict(seed=6, clips=["x", "b"])):
            with self.assertRaises(ValueError):
                summarize(self.source, [a, self.save("bad", **bad)])

    def test_engine_and_controller_stay_fixed_across_seeds(self):
        setup = dict(method="nablamimic", engine="native", balance=True)
        a = self.save("a", **setup)
        summary = summarize(self.source, [a])
        self.assertEqual((summary["engine"], summary["balance"]), ("native", True))
        for patch in (dict(engine="other"), dict(engine="mujoco"), dict(balance=False),
                      dict(balance=1), dict(method="xmimic")):
            with self.assertRaises(ValueError):
                summarize(self.source, [a, self.save("b", seed=3, **dict(setup, **patch))])

    def test_invalid_checkpoint_and_progress(self):
        for patch in (dict(offset_rad=[-0.09]), dict(reload_matches=False), dict(history=[]),
                      dict(source_sha256="wrong"), dict(after=candidate(1, True))):
            with self.assertRaises(ValueError):
                summarize(self.source, [self.save("bad", **patch)])
        a = self.save("a")
        (a / "policy.jls").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            summarize(self.source, [a])


if __name__ == "__main__":
    unittest.main()
