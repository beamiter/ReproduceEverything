"""PyTorch ACT reference. Use --compare to check every gradient against Julia."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from reference import batch, load, upstream

ROOT = Path(__file__).resolve().parents[1]
# Standard fixture, single supervised action without KL, then a complete chunk.
CASES = [("lerobot", 83, 10), ("lerobot", 1, 0), ("original", 100, 10)]


def backward(cls, policy, valid, beta):
    model, stats = load(policy, cls)
    with ZipFile(ROOT / f"test/{policy}.zip") as z:
        rgb = np.frombuffer(z.read("0.rgb"), dtype=np.uint8).reshape(480, 640, 3)
        chunks = json.loads(z.read("trace.json"))["chunks"]
    x = batch(rgb, chunks[0]["state"], stats)
    target = (torch.tensor(chunks[1]["actions"])[None] - stats["action.mean"]) / (stats["action.std"] + 1e-8)
    mask = torch.arange(100)[None] >= valid
    torch.manual_seed(42)
    noise = torch.randn(32)
    torch.manual_seed(42)
    prediction, (mu, logvar) = model(dict(x, action=target, action_is_pad=mask))
    l1 = ((prediction - target).abs() * ~mask[..., None]).mean()
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum()
    loss = l1 + beta * kl
    loss.backward()
    info = dict(policy=policy, valid_steps=valid, beta=beta, noise=noise.tolist(),
                l1=l1.item(), kl=kl.item(), total=loss.item())
    return info, model


def gradients(model):
    for name, p in model.named_parameters():
        grad = p.grad.detach().numpy()
        # Julia flattens filters with input channel varying before x and y.
        if grad.ndim == 4:
            grad = grad.transpose(0, 2, 3, 1).reshape(grad.shape[0], -1)
        yield name, grad


def export_reference(cls, directory):
    cases = []
    for index, case in enumerate(CASES):
        info, model = backward(cls, *case)
        tensors = []
        with (directory / f"{index}.f32").open("wb") as output:
            for name, grad in gradients(model):
                tensors.append(dict(name=name, shape=grad.shape[::-1]))
                grad.astype("<f4", copy=False).tofile(output)
        cases.append(dict(**info, tensors=tensors))
        del model
    (directory / "reference.json").write_text(json.dumps(
        dict(torch=torch.__version__, cases=cases), allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true",
                        help="run all three cases and write runs/gradient_comparison.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cls = upstream()["ACT"]
    if args.compare:
        with TemporaryDirectory() as tmp:
            export_reference(cls, Path(tmp))
            subprocess.run(["julia", "--startup-file=no", "-O1", f"--project={ROOT}",
                            str(ROOT / "validation/compare_gradient.jl"), tmp], check=True)
        return

    # Preserve the original compact fixture generation command.
    _, model = backward(cls, *CASES[0])
    result = {}
    for name, grad in gradients(model):
        grad = grad.reshape(-1)
        i = int(abs(grad).argmax())
        result[name] = dict(index=i+1, value=float(grad[i]), norm=float(np.linalg.norm(grad)))
    path = ROOT / "runs/full_gradient.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(len(result), "parameter tensors checked")


if __name__ == "__main__":
    main()
