"""Offline autograd reference for one masked ACT chunk, without any optimizer step."""
from pathlib import Path
import json
from zipfile import ZipFile

import torch
import numpy as np

from reference import batch, load, upstream

ROOT = Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(1)
    model, stats = load("lerobot", upstream()["ACT"])
    with ZipFile(ROOT / "test/lerobot.zip") as z:
        rgb = np.frombuffer(z.read("0.rgb"),dtype=np.uint8).reshape(480,640,3)
        chunks = json.loads(z.read("trace.json"))["chunks"]
    x = batch(rgb, chunks[0]["state"], stats)
    target = (torch.tensor(chunks[1]["actions"])[None] - stats["action.mean"]) / (stats["action.std"]+1e-8)
    mask = torch.arange(100)[None] >= 83
    torch.manual_seed(42)
    prediction, (mu, logvar) = model(dict(x,action=target,action_is_pad=mask))
    loss = ((prediction-target).abs() * ~mask[...,None]).mean()
    loss = loss - 5 * (1 + logvar - mu.square() - logvar.exp()).sum()
    loss.backward()
    result = {}
    for name,p in model.named_parameters():
        grad = p.grad.detach().numpy()
        # Julia stores conv filters in (input channel, x, y) order.
        if grad.ndim == 4:
            grad = grad.transpose(0,2,3,1)
        grad = grad.reshape(-1)
        i = int(abs(grad).argmax())
        result[name] = dict(index=i+1,value=float(grad[i]),norm=float(np.linalg.norm(grad)))
    path = ROOT / "runs/full_gradient.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(len(result), "parameter tensors checked")


if __name__ == "__main__":
    main()
