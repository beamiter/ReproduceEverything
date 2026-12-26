"""Offline checks on the paired walker audit. No assets or packages required."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import scratch, walking
    from .test_walking import episode
else:
    import scratch
    import walking
    from test_walking import episode


class ScratchAudit(unittest.TestCase):
    def test_policy_declarations(self):
        config = dict(scratch.BUDGET, policy_sha256="digest")
        ep = dict(mode="scratch", model="trained", seed=2, config=config)

        def check(item):
            scratch.check_trace(item, 2, "trained", "digest")

        check(ep)
        for invalid in (dict(mode="walk_mpc"), dict(model="initial"), dict(seed=3)):
            with self.assertRaises(ValueError):
                check({**ep, **invalid})
        for invalid in (dict(preview_steps=1), dict(official_weights=True),
                        dict(policy_calls=501), dict(env_steps=499), dict(official_weights=0),
                        dict(policy_sha256="changed")):
            with self.assertRaises(ValueError):
                check(dict(ep, config={**config, **invalid}))

    def test_paired_audit(self):
        self.assertTrue(set(scratch.PRIMARY).isdisjoint(scratch.FRESH))
        self.assertEqual(len(set(scratch.SPLITS["both"])), 120)
        with TemporaryDirectory() as d:
            root = Path(d)
            before, after = (root/"initial.bin", root/"trained.bin")
            for path in (before, after):
                path.write_bytes(path.name.encode())
                group = path.stem
                config = dict(scratch.BUDGET, policy_sha256=sha256(path.read_bytes()).hexdigest())
                ep = dict(episode(speed=0. if path == before else 1.),
                          model=group, mode="scratch", config=config)
                (root/group).mkdir()
                for seed in scratch.PRIMARY:
                    (root/group/f"{seed}.json").write_text(json.dumps(dict(ep, seed=seed)))

            result = scratch.audit(root, before, after)
            self.assertEqual(result["groups"]["initial"]["walk_successes"], 0)
            self.assertEqual(result["groups"]["trained"]["walk_successes"], 20)
            self.assertFalse(result["replayed"])
            with self.assertRaisesRegex(ValueError, "distinct"):
                scratch.audit(root, before, before)
            with self.assertRaisesRegex(ValueError, "Checkpoint mismatch"):
                scratch.audit(root, after, before)
            with self.assertRaisesRegex(ValueError, "Holdout mismatch"):
                scratch.audit(root, before, after, split="fresh")

            p = root/"trained"/"1.json"
            ep["observations"][0][20] = 1.
            p.write_text(json.dumps(ep))
            with self.assertRaisesRegex(ValueError, "initial observation"):
                scratch.audit(root, before, after)
            p.rename(p.with_name("101.json"))
            with self.assertRaisesRegex(ValueError, "Holdout mismatch"):
                scratch.audit(root, before, after)

    def test_contact_measurement(self):
        def mask(*pairs):
            return walking._contact_mask(pairs, 0, 4, 7)
        self.assertEqual(mask((4, 0), (0, 4), (4, 7)), 1)
        self.assertEqual(mask((0, 7), (4, 0)), 3)
        self.assertEqual(mask((0, 7), (0, 2)), 6)
        contacts = walking._contact_metrics([1, 1, 3, 2, 0, 1, 5, 2])
        self.assertEqual(contacts["single_foot_exchanges"], 2)
        self.assertEqual(contacts["flight_fraction"], 1/8)
        self.assertEqual(contacts["nonfoot_contact_fraction"], 1/8)
        self.assertEqual(sum(v for k, v in contacts.items() if k.endswith("_fraction")), 1.)


if __name__ == "__main__":
    unittest.main()
