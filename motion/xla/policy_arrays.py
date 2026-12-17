"""Pack a release policy for standalone Julia inference and compute reference actions.

Layout is row-major Float32 on disk. A single allocation and a reversed shape
produce a Julia array with features on the leading axis.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from report import digest, read
from sources import verify


def inputs(method, root, run, checkpoint, count):
    rng = np.random.default_rng(173)
    info, tensors = {}, {}

    def random(*shape):
        return rng.standard_normal((count, *shape), dtype=np.float32) * .35

    def layers(key, tree):
        info[key] = len(tree)
        for i, layer in enumerate(tree):
            for field, arr in layer.items():
                tensors[f"{key}.{i}.{field}"] = arr

    if method.startswith("xsoma"):
        from xsoma import nets
        from xsoma.evaluate import load_policy
        p = load_policy(str(checkpoint))
        layers("policy", p)
        x = random(p[0]["w"].shape[0])
        tensors.update(obs=x, expected=jax.jit(nets.pi_apply)(p, x))
    elif method == "nablamimic":
        from nablapo.core import checkpoint as ck
        from nablapo.nets import actor
        spec = read(run / "policy_spec.json")["network"]
        if (spec["family"], spec["activation"], spec["norm"]) != ("enc_dec", "silu", "ln1p"):
            raise ValueError("Only the released LAFAN1 actor is supported")
        spec = actor.ActorSpec(**{**spec, "precision": "fp32", "hidden": tuple(spec["hidden"])})
        raw, _ = ck.read(checkpoint)
        p = ck.restore(raw, "actor", actor.init(jax.random.key(0), spec))
        for name in ("enc", "dec"):
            layers(name, [dict(zip(("w", "b", "g", "beta"), values)) for values in p[name]])
        if spec.input_norm:
            tensors["input_mean"], tensors["input_var"] = p["obs_norm"]
        info.update(tail=spec.decoder_tail, eps=spec.input_norm_eps, normalize=spec.input_norm)
        h, g = random(spec.hist_dim), random(spec.goal_dim)
        tensors.update(obs=h, goal=g, expected=jax.jit(actor.make(spec)[0])(p, h, g))
    else:
        from xmimic import nets
        from xmimic.motion import GOAL_Q_OFFSET
        from xmimic.evaluate import load_ckpt
        from xmimic.model import load_meta
        meta = load_meta()
        p, b, _ = load_ckpt(str(checkpoint))
        for name in ("enc", "dec"):
            layers(name, p[name])
        for name in b:
            for f in ("mean", "var"):
                tensors[name + "." + f] = b[name][f]
        rest = np.array(meta["default_joint_pos"], np.float32)
        scale = np.array(meta["action_scale"], np.float32)
        ref = (GOAL_Q_OFFSET, jnp.asarray(rest), jnp.asarray(scale))
        with np.load(checkpoint, allow_pickle=False) as z:
            h0, g0 = z["test_oh"], z["test_g"]
        if count < len(h0):
            raise ValueError("Use at least four rows for the checkpoint's own action vectors")

        def extend(v):
            # Keep the original vectors intact, then perturb each repeated row.
            batch = v[np.arange(count) % len(v)]
            batch[len(v):] += random(*v.shape[1:])[len(v):] * 0.1
            return batch

        h, g = extend(h0), extend(g0)
        tensors.update(obs=h, goal=g, rest=rest, scale=scale,
                       expected=jax.jit(lambda p,b,h,g: nets.pi_apply(p,b,h,g,ref))(p,b,h,g))
        info["offset"] = GOAL_Q_OFFSET
    return info, tensors


def pack(root, run, out, count):
    method = read(run / "launch.json")["method"]
    release = method if method.startswith("xsoma") or method == "nablamimic" else "xmimic"
    verify(root, release)
    sys.path.insert(0, str(root / release))
    os.chdir(root / release)
    pattern = "ckpt/actor_*.npz" if method == "nablamimic" else "ckpt/*.npz" if method.startswith("xsoma") else "ckpt_*.npz"
    checkpoint = sorted(run.glob(pattern))[-1]
    sha = digest(checkpoint)
    if read(run / "summary.json")["last_weights_sha256"] != sha:
        raise ValueError("Checkpoint differs from the evaluated policy")
    info, tensors = inputs(method, root, run, checkpoint, count)
    out.mkdir(parents=True, exist_ok=False)
    shapes = []
    with (out / "arrays.bin").open("wb") as f:
        for name, x in tensors.items():
            arr = np.asarray(x, dtype="<f4", order="C")
            if not np.isfinite(arr).all():
                raise ValueError(name)
            shapes.append(dict(name=name, dims=arr.shape))
            f.write(arr.tobytes())
    info.update(method=method, checkpoint_sha256=sha, arrays_sha256=digest(out / "arrays.bin"),
                arrays=shapes, reference_backend=jax.default_backend(), batch=count)
    (out / "policy.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Packed {method} from {checkpoint.name} with {count} reference actions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=512)
    args = parser.parse_args()
    pack(args.sources.resolve(), args.run.resolve(), args.output.resolve(), args.batch)
