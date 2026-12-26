"""Check the forward diffusion loss and the last layer gradient with the real policy."""
import json
from unittest.mock import patch
import numpy as np
import torch
import zarr
from reference import ROOT, load_policy


def main():
    torch.set_num_threads(1)
    policy = load_policy()
    policy.requires_grad_(False)
    policy.model.head.requires_grad_(True)
    results = []
    with zarr.ZipStore(str(ROOT / "assets/pusht.zip"), mode="r") as archive:
        group = zarr.open(archive, path="pusht/pusht_cchi_v7_replay.zarr", mode="r")
        ends = group["meta/episode_ends"][:]
        parts = [group["data/keypoint"][:].reshape(-1, 18), group["data/state"][:, :2]]
        obs = np.concatenate(parts, axis=1)
        act = group["data/action"][:]
    for episode, step, t in [(0, 0, 0), (1, 57, 50), (205, -2, 99)]:
        lo, hi = (ends[episode-1] if episode else 0), ends[episode]
        if step < 0:
            step += hi - lo
        idx = np.clip(lo + step - 1 + np.arange(10), lo, hi - 1)
        batch = {"obs": torch.from_numpy(obs[idx][None]), "action": torch.from_numpy(act[idx][None])}
        noise = torch.tensor(np.random.RandomState(42+t).randn(1, 10, 2), dtype=torch.float32)
        policy.zero_grad(set_to_none=True)
        with patch("torch.randn", return_value=noise), patch("torch.randint", return_value=torch.tensor([t])):
            loss = policy.compute_loss(batch)
        loss.backward()
        head = policy.model.head
        results.append(dict(episode=episode+1, step=int(step+1), t=t, loss=loss.item(),
                            weight_grad=head.weight.grad.tolist(), bias_grad=head.bias.grad.tolist()))
    folder = ROOT / "runs"
    folder.mkdir(exist_ok=True)
    (folder / "objective.json").write_text(json.dumps(results, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
