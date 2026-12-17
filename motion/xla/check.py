"""Compare Lux forward passes and Enzyme pullbacks against the pinned learners."""
import argparse
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from lux_hlo import BF16, F32, LuxGraphs
from networks import install_xmimic, install_xsoma


def compare(name, a, b, *, tol=0.005):
    if jax.tree.structure(a) != jax.tree.structure(b):
        raise AssertionError(name)
    errors = []
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        if x.shape != y.shape or x.dtype != y.dtype:
            raise AssertionError((name, x.shape, y.shape, x.dtype, y.dtype))
        x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"Nonfinite {name}")
        errors.append(float(np.linalg.norm(x-y) / max(np.linalg.norm(x), 1e-5)))
    print(f"{name}  max relative L2 = {max(errors):.6g}", flush=True)
    if max(errors) > tol:
        raise AssertionError((name, errors))
    return max(errors)


def run(root, graphs):
    if jax.default_backend() != "gpu":
        raise RuntimeError("The benchmark requires a GPU")
    sys.path[:0] = [str(root / m) for m in ("xsoma", "xmimic")]
    from xsoma import nets as xs
    from xmimic import nets as xm, fast_nets as fast

    sx, mx, fx, dw = xs.mlp_apply, xm.mlp_apply, fast.mlp_apply, fast.deferred_grads
    install_xsoma(graphs)
    install_xmimic(graphs)
    key = jax.random.PRNGKey(8)
    results = {}

    def check(name, old, new, layers, *, act=jax.nn.elu, fast_path=False, kw=None):
        n_in, n_out = layers[0]["w"].shape[0], layers[-1]["w"].shape[1]
        x = jax.random.normal(key, (2, 64, n_in))
        dy = jax.random.normal(key, (2, 64, n_out))
        def evaluate(f):
            def objective(p, u):
                y = f(p, u, act, **(kw or {}))
                if fast_path:
                    y = y[0]
                return (y * dy).sum(), y
            fn = jax.jit(jax.value_and_grad(objective, argnums=(0, 1), has_aux=True))
            (_, y), grads = fn(layers, x)
            return y, grads

        ref, got = evaluate(old), evaluate(new)
        results[name] = dict(output=compare(name + ".out", ref[0], got[0]),
                             grad=compare(name + ".grad", ref[1], got[1]))

    pi = xs.pi_init(key, 100, 29)
    wm = xs.mlp_init(key, [200, 512, 512, 512, 70], layer_norm=True)
    for rounded in (True, False):
        check(f"xsoma.pi.{rounded}", sx, xs.mlp_apply, pi, kw=dict(ln_eps=1e-6, out_bf16=rounded))
        check(f"xsoma.wm.{rounded}", sx, xs.mlp_apply, wm, act=jax.nn.silu, kw=dict(out_bf16=rounded))
    xm.MM_OUT = BF16
    for name, widths, ln in (("world", [133, 1024, 1024, 1024, 70], True),
                             ("encoder", [730, 2048, 1024, 512, 256, 32], False),
                             ("decoder", [1022, 2048, 1024, 512, 256, 29], False),
                             ("value", [914, 256, 128, 1], False)):
        p = xm.mlp_init(key, widths, layer_norm=ln)
        act = jax.nn.silu if ln else jax.nn.elu
        check("reference." + name, mx, xm.mlp_apply, p, act=act)
        check("fast." + name, fx, fast.mlp_apply, p, act=act, fast_path=True)
    inputs = [jax.random.normal(key, (4, 256, 512)).astype(BF16)]
    taps = [jax.random.normal(key, (4, 256, 128)).astype(BF16)]
    results["deferred"] = compare("deferred", jax.jit(dw)(inputs, taps), jax.jit(fast.deferred_grads)(inputs, taps))
    if set(graphs.lowerings) != (set(graphs.modules) - {"affine_f32"}) | {"affine_mixed"}:
        raise AssertionError(graphs.lowerings)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("kernels", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    graph = LuxGraphs(args.kernels)
    result = run(args.sources.resolve(), graph)
    args.out.write_text(json.dumps(dict(checks=result, **graph.audit()), indent=2) + "\n")
