"""CPU tests. Set MIMICNOW_ROOT and MIMICNOW_REPLAY for the optional training round-trip."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    import finetune
    import convert_actor
finally:
    sys.path.pop(0)


class LearnerTest(unittest.TestCase):
    def test_detached_returns(self):
        rewards = torch.tensor([[1.], [2.]], requires_grad=True)
        dones = torch.tensor([[0.], [1.]])
        values = torch.tensor([[5.], [7.], [9.]])
        result = finetune.lambda_returns(rewards, dones, values)
        expected = torch.tensor([[1 + .99 * (.05*7 + .95*2)], [2.]])
        self.assertTrue(torch.allclose(result, expected))
        self.assertFalse(result.requires_grad)

    def test_replay(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "episode.npz"
            state = np.zeros((3, 76), dtype=np.float32)
            state[:, 3:12] = np.eye(3).flatten()
            data = dict(states=state, reference=state.copy(), actions=np.zeros((2, 29)))
            np.savez(path, **data)
            self.assertEqual(finetune.read_replay(path)[-1].abs().sum().item(), 0.)
            np.savez(path, **data, initial_action=np.ones(29), lookahead=state)
            states, actions, refs, initial = finetune.read_replay(path)
            self.assertEqual((len(states[0]), len(actions), len(refs[0])), (3, 2, 6))
            self.assertTrue(torch.equal(initial, torch.ones(29)))
            for bad in (dict(actions=np.zeros((3, 29))), dict(lookahead=np.zeros((10, 76))),
                        dict(initial_action=np.zeros(28)), dict(initial_action=np.full(29, np.nan)),
                        dict(fps=60), dict(reference=np.zeros_like(state))):
                np.savez(path, **(data | bad))
                with self.assertRaises(ValueError):
                    finetune.read_replay(path)

    @unittest.skipUnless(os.getenv("MIMICNOW_ROOT") and os.getenv("MIMICNOW_REPLAY"),
                         "needs upstream source, seed 0, robot geometry and simulator replay")
    def test_training_round_trip(self):
        root = Path(os.environ["MIMICNOW_ROOT"])
        replay = os.environ["MIMICNOW_REPLAY"]
        checkpoint = root / "checkpoints" / "mimicnow_seed0.pt"
        with TemporaryDirectory() as directory:
            pt, npz, world, report = (Path(directory) / name for name in
                                      ("policy.pt", "policy.npz", "world.npz", "results.json"))
            subprocess.run([sys.executable, SCRIPTS / "finetune.py", "--upstream", root,
                            "--checkpoint", checkpoint, "--replay", replay, "--output", pt,
                            "--world", world, "--report", report, "--wm-steps", "4", "--actor-steps", "2",
                            "--batch", "4", "--horizon", "2", "--window", "2"], check=True)
            stats = json.loads(report.read_text())
            self.assertGreater(stats["parameter_delta_l2"], 0)
            self.assertEqual(stats["ema_averaged_updates"], 1)
            self.assertNotEqual(stats["wm_loss_before"], stats["wm_loss_after"])
            self.assertTrue(all(step["actor_grad_norm"] > 0 for step in stats["updates"]))
            convert_actor.convert(pt, npz, upstream=root)
            with np.load(npz) as data:
                self.assertTrue(np.isfinite(data["oracle_action"]).all())
            from mimicnow.networks import WorldModel
            from mimicnow.mdp import normalize_xi

            wm = WorldModel(hidden=(128, 128))
            with np.load(world) as data, torch.no_grad():
                wm.load_state_dict({k: torch.tensor(data[k]).reshape(v.shape)
                                    for k, v in wm.state_dict().items()})
                states = finetune.unpack(torch.from_numpy(data["sample_states"]))
                actions = torch.from_numpy(data["sample_actions"])
                xi = torch.zeros(len(actions), 33)
                xi[:, 0] = 1
                nxt = wm.step(states, actions, normalize_xi(xi))
                actual = torch.cat([s.flatten(1) for s in nxt], 1).numpy()
                np.testing.assert_allclose(actual, data["sample_next"], atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
