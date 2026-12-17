"""Compare the released v2 and NablaMimic networks against the Lux/XLA implementations."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys


def test(sources, kernels, suite):
    if suite == "v2":
        os.environ["XMIMIC_XLA_DESC"] = "none"
        sys.path[:0] = [str(sources / name) for name in ("xmimic2", "xsoma2")]
        for name in ("xmimic2", "xsoma2"):
            preset = runpy.run_path(str(sources / name / "train.py"))
            preset["form"](["--form", "best1"])
            preset["runtime_defaults"]()

    import jax
    import jax.numpy as jnp
    from check import compare
    from lux_hlo import LuxGraphs, BF16
    from networks import install_nabla, install_xsoma, install_xmimic

    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU required")
    graphs = LuxGraphs(kernels)
    key = jax.random.PRNGKey(41)
    checks = {}

    def parity(label, f, g, params, n, d, *, frozen=False):
        x = jax.random.normal(key, (512, n))
        dy = jax.random.normal(key, (512, d))

        def run(fn):
            def loss(p, x):
                y = fn(p, x)
                return (y.astype(jnp.float32) * dy).sum(), y
            jit = jax.jit(jax.value_and_grad(loss, argnums=1 if frozen else (0, 1), has_aux=True))
            (_, y), grad = jit(params, x)
            return y, grad
        a, b = run(f), run(g)
        checks[label] = dict(output=compare(label + ".out", a[0], b[0]),
                             grad=compare(label + ".grad", a[1], b[1]))

    if suite == "nabla":
        from nablapo.nets import mlp
        native = mlp.mlp_apply
        install_nabla(graphs)
        # Of the 686 goal features, the final six anchor coordinates are
        # decoded with the 930 history features and 32 latent coordinates.
        for label, sizes in (("encoder", [680, 2048, 1024, 512, 256, 32]),
                             ("decoder", [968, 2048, 1024, 512, 256, 29]),
                             ("critic", [825, 256, 128, 1])):
            p = mlp.mlp_init(key, sizes, norm="ln1p", init="mup")
            parity(label,
                   lambda p, x: native(p, x, "silu", "ln1p", "bf16x"),
                   lambda p, x: mlp.mlp_apply(p, x, "silu", "ln1p", "bf16x"),
                   p, sizes[0], sizes[-1])
    else:
        from xsoma import nets as xs, fast
        from xmimic import nets as xm, fast_nets
        sx, mx = fast.mlp_apply, fast_nets.mlp_apply
        install_xsoma(graphs, v2=True)
        install_xmimic(graphs, v2=True)
        for label, kind, p, eps in (("xsoma.pi", "elu", xs.pi_init(key, 100, 29, norm="rms"), 1e-6),
                                    ("xsoma.wm", "silu", xs.mlp_init(key, [200, 512, 512, 70],
                                                                     layer_norm=True, norm="rms"), 1e-5)):
            parity(label,
                   lambda p, x: sx(p, x, kind, eps, BF16, lnk=True)[0],
                   lambda p, x: fast.mlp_apply(p, x, kind, eps, BF16, lnk=True)[0],
                   p, p[0]["w"].shape[0], p[-1]["w"].shape[1])
        for frozen in (True, False):
            wm = xm.mlp_init(key, [133, 1024, 1024, 1024, 70], norm="rms")
            parity(f"xmimic.wm.{frozen}",
                   lambda p, x: mx(p, x, jax.nn.silu, frozen=frozen)[0],
                   lambda p, x: fast_nets.mlp_apply(p, x, jax.nn.silu, frozen=frozen)[0],
                   wm, 133, 70, frozen=frozen)
        for name, widths in (("enc", [730, 1024, 512, 256, 32]),
                             ("dec", [1022, 2048, 1024, 512, 256, 29]),
                             ("critic", [914, 256, 128, 1])):
            params = xm.mlp_init(key, widths)
            parity("xmimic." + name,
                   lambda p, x: mx(p, x, jax.nn.elu)[0],
                   lambda p, x: fast_nets.mlp_apply(p, x, jax.nn.elu)[0], params, widths[0], widths[-1])
        for method in ("xmimic", "xsoma"):
            if not graphs.networks[method + ".fused_rms"]:
                raise RuntimeError(f"No {method} RMSNorm FFI kernel was exercised")
    return dict(checks=checks, **graphs.audit())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("suite", choices=("v2", "nabla"))
    a = parser.parse_args()
    result = test(a.sources.resolve(), a.kernels, a.suite)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
