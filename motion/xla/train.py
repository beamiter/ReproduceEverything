"""Run a Lux/XLA learner. Invoke evaluate.py in a clean process afterwards."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time

from assets import verify_assets
from environment import runtime
from report import validate_lux
from sources import RELEASES, verify


def options_for(args, run):
    method = args.method
    if method == "nablamimic":
        options = ["configs/lafan1_tracking.toml", "--out", str(run), "--set", f"run.seed={args.seed}"]
        if args.iterations:
            options.append(f"run.updates={args.iterations}")
        return options
    options = ["--log_dir", str(run), "--seed", str(args.seed)]
    if method.startswith("xsoma"):
        # Disable the in-process evaluator. Score the entire set in a fresh upstream process.
        control = args.protocol in ("matched", "strict")
        minutes = args.minutes or {"matched": 3.2, "strict": .6}.get(args.protocol, 15)
        fine = control or method == "xsoma2" and minutes < 2
        interval = "0.001" if control else "0" if fine else "0.25"
        options += ["--ckpt_minutes", interval, "--minutes", str(minutes),
                    "--eval_n", "0", "--jax_cache", os.environ.get("JAX_COMPILATION_CACHE_DIR", "~/.cache/xsoma/jax")]
        if fine:
            options += ["--log_every", "25"]
        if args.protocol == "strict":
            options += ["--lib_start", "0", "--prime", "0"]
    elif method == "blinkmimic":
        # The reference learner implements BlinkMimic PRESET[main]. Match the
        # original constraint budget and avoid XMimic's deferred weight updates.
        options += ["--learner", "reference", "--njmax", "500", "--iterations", str(args.iterations or 3500)]
    else:
        budget = {"instanttrack": 6, "xmimic": 6.2, "xmimic2": 1.6}[method]
        if args.protocol == "main":
            budget = 30
            options += ["--ckpt_every", "2000"]
        options += ["--iterations", str(args.iterations or 100000),
                    "--max_minutes", str(args.minutes or (0 if args.iterations else budget))]
        if method == "instanttrack":
            options += ["--njmax", "500", "--eprobe_async", "10"]
        if method == "xmimic" and args.njmax is not None:
            options += ["--njmax", str(args.njmax)]
    return options


def train(args):
    run = args.output.resolve()
    root, kernels = args.sources.resolve(), args.kernels.resolve()
    method = args.method
    upstream = "xmimic" if method in ("instanttrack", "blinkmimic") else method
    releases = [verify(root, m) for m in sorted({upstream, method})]
    assets = verify_assets(root, method)
    versions = runtime(root, method, False, os.environ)
    source = root / upstream
    options = options_for(args, run)
    v2 = method in ("xsoma2", "xmimic2")
    sys.path.insert(0, str(source))
    os.chdir(source)
    os.environ.setdefault("JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS", "false")
    if method == "nablamimic":
        os.environ["LAFAN1_G1_DIR"] = str(root / "xmimic/data/lafan1_g1")
        os.environ["MENAGERIE_DIR"] = str(root / "mujoco_menagerie")
    elif "xla_gpu_enable_triton_gemm" not in os.environ.get("XLA_FLAGS", ""):
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_triton_gemm=false").strip()
    if v2:
        # Retain the accelerator's real bandwidth and clock description. The
        # upstream Hopper cost-model override is unnecessary on Blackwell.
        os.environ["XMIMIC_XLA_DESC"] = "none"
        preset = runpy.run_path(str(source / "train.py"))
        options = preset["form"](["--form", "best1", *options])
        preset["runtime_defaults"]()

    import jax
    from lux_hlo import LuxGraphs
    from networks import install_xsoma, install_xmimic, install_nabla

    graphs = LuxGraphs(kernels)
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"GPU required, found {jax.devices()}")
    print(f"Lux on {jax.devices()[0].device_kind} via Reactant / XLA, {graphs.manifest['versions']}", flush=True)
    if method.startswith("xsoma"):
        install_xsoma(graphs, v2)
        from xsoma.train import main
    elif method == "nablamimic":
        install_nabla(graphs)
        from nablapo.cli.train import main
    else:
        install_xmimic(graphs, v2)
        from xmimic.config import parse_args
        from xmimic import single_gpu

        def main(argv):
            config = parse_args(argv)
            if method == "instanttrack":
                from instant import InstantConfig, InstantTrack
                config = InstantConfig(**vars(config))
                single_gpu.trainer_class = lambda cfg: InstantTrack
            if method in ("instanttrack", "blinkmimic") and args.protocol != "aot":
                from release_clock import train as train_release
                return train_release(single_gpu.trainer_class(config)(config), args.protocol == "main")
            single_gpu.run(config)

    run.mkdir(parents=True, exist_ok=False)
    audit = dict(method=method, seed=args.seed, options=options, upstream=releases, assets=assets,
                 device=jax.devices()[0].device_kind, runtime=versions,
                 sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in Path(__file__).parent.glob("*.py")})
    if args.protocol or method in ("instanttrack", "blinkmimic"):
        audit["protocol"] = args.protocol or "fine"
    (run / "launch.json").write_text(json.dumps(audit, indent=2) + "\n")
    t = time.monotonic()
    main(options)
    elapsed = time.monotonic() - t
    result = graphs.audit()
    validate_lux(method, result)
    result["wall_seconds_including_compile"] = elapsed
    (run / "lux.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Lux graph lowerings", dict(graphs.lowerings), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=[*RELEASES, "deltamimic"])
    p.add_argument("sources", type=Path)
    p.add_argument("kernels", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--njmax", type=int, help="XMimic v1 training only, default 256 in the release")
    protocols = {"instanttrack": ("main", "fine", "aot"), "blinkmimic": ("fine", "aot"),
                 "xsoma": ("matched",), "xsoma2": ("strict",)}
    p.add_argument("--protocol", choices=sorted({k for choices in protocols.values() for k in choices}))
    budgets = p.add_mutually_exclusive_group()
    budgets.add_argument("--minutes", type=float)
    budgets.add_argument("--iterations", type=int)
    a = p.parse_args()
    if a.method == "deltamimic":
        a.method = "nablamimic"
    if a.protocol and a.protocol not in protocols.get(a.method, ()):
        p.error(f"Unsupported protocol {a.protocol} for {a.method}")
    if a.protocol == "main" and a.iterations is not None:
        p.error("Use --minutes for the main protocol")
    if a.njmax is not None and (a.method != "xmimic" or a.njmax <= 0):
        p.error("Use a positive --njmax with XMimic v1 only")
    if not 0 <= a.seed < 2**32:
        p.error("Seed must fit in UInt32")
    if a.iterations is not None and (a.iterations <= 0 or a.method.startswith("xsoma")):
        p.error("Use a positive iteration budget for motion tracking, --minutes for XSoma")
    if a.minutes is not None and (not math.isfinite(a.minutes) or a.minutes <= 0 or a.method in ("blinkmimic", "nablamimic")):
        p.error("BlinkMimic and NablaMimic take iteration budgets. Minutes must be positive")
    train(a)
