"""Training-path and temporal aggregation checks independent of Julia."""
from pathlib import Path
from zipfile import ZipFile
import json

import numpy as np
import torch

from reference import batch, load, upstream


def check(name, cls, root):
    model, stats = load(name, cls)
    model.requires_grad_(False)
    model.action_head.requires_grad_(True)
    with ZipFile(root / (name + ".zip")) as z:
        rgb = np.frombuffer(z.read("0.rgb"), dtype=np.uint8).reshape(480,640,3)
        trace = json.loads(z.read("trace.json"))
    # Absolute targets from a later time interval, with a 17-step padded tail.
    actions = torch.tensor(trace["chunks"][1]["actions"])[None]
    target = (actions - stats["action.mean"]) / (stats["action.std"] + 1e-8)
    mask = torch.arange(100)[None] >= 83
    x = batch(rgb, trace["chunks"][0]["state"], stats)
    torch.manual_seed(42)
    eps = torch.randn(32)
    torch.manual_seed(42)
    out, (mu, logvar) = model(dict(x, action=target, action_is_pad=mask))
    l1 = ((target - out).abs() * ~mask[..., None]).mean()
    kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum()
    loss = l1 + 10 * kl
    loss.backward()
    grad = model.action_head.weight.grad
    return dict(noise=eps.tolist(), l1=l1.item(), kl=kl.item(), total=loss.item(),
                grad=grad.tolist(), bias=model.action_head.bias.grad.tolist())


def main():
    root = Path("runs/python")
    torch.set_num_threads(1)
    code = upstream()
    result = {name: check(name,code["ACT"],root) for name in ("lerobot", "original")}
    avg = code["ACTTemporalEnsembler"](0.01,100)
    result["ensemble"] = [
        avg.update((torch.arange(100).float()[None,:,None] + step*3)).item()
        for step in range(125)
    ]
    (root / "training.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
