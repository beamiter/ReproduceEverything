"""Run the release evaluator in a fresh process, using the weights from train.py."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from assets import verify_assets
from environment import runtime
from sources import verify


def limit_cpus(env):
    """Bound compiler parallelism on a shared host without changing the evaluation grid."""
    if "MIMIC_EVAL_CPUS" not in env:
        return None
    n = int(env["MIMIC_EVAL_CPUS"])
    if n <= 0:
        raise ValueError("MIMIC_EVAL_CPUS must be positive")
    allowed = sorted(os.sched_getaffinity(0))[:n]
    os.sched_setaffinity(0, allowed)
    return allowed


def blink_batches(converted, call):
    """Replicate scripts/reproduce.sh, including which worlds run together."""
    checkpoints = sorted(converted.glob("ckpt_*.pt"))
    lines = []
    for name, group in (("early", 9), ("main", 26)):
        files = [p for p in checkpoints if (int(p.stem[5:]) < 1000) == (name == "early")]
        if not files:
            continue
        part = converted / ("eval_" + name)
        part.mkdir(exist_ok=True)
        shutil.copyfile(converted / "args.json", part / "args.json")
        for p in files:
            link = part / p.name
            if not link.is_symlink():
                link.symlink_to(Path("..") / p.name)
            if link.resolve() != p.resolve():
                raise ValueError(f"Stale checkpoint link: {link}")
        call("tools/eval_batch.py", "--run_dir", part, "--group", str(group), "--reps", "4")
        rows = (part / "eval_r4.csv").read_text().splitlines(keepends=True)
        if lines and lines[0] != rows[0]:
            raise ValueError("Inconsistent BlinkMimic CSV headers")
        lines.extend(rows[1:] if lines else rows)
        for p in files:
            name_json = p.stem + "_eval_r4.json"
            shutil.copyfile(part / name_json, converted / name_json)
    (converted / "eval_r4.csv").write_text("".join(lines))


def evaluate(root, run):
    launch = json.loads((run / "launch.json").read_text())
    method = launch["method"]
    if json.loads((run / "lux.json").read_text())["backend"] != "gpu":
        raise ValueError("Cannot certify a CPU run")
    release = method if method != "xmimic2" else "xmimic"  # v2 uses the untouched v1 evaluator
    source = root / release
    pins = [verify(root, release)]
    assets = verify_assets(root, method, evaluation=True)
    env = os.environ.copy()
    cpus = limit_cpus(env)
    versions = runtime(root, method, True, env)
    if cpus:
        versions["cpu_affinity"] = cpus
    commands = []

    def call(*args):
        commands.append([str(x) for x in args])
        subprocess.run([sys.executable, *args], cwd=source, env=env, check=True)

    if method in ("xsoma", "xsoma2"):
        if (run / "eval.jsonl").exists():
            raise FileExistsError("The evaluator appends. Use a fresh run to avoid duplicate rows")
        call("-m", "xsoma.evaluate", run, "--n", "2048", "--scale", "0.5", "--sole_friction", "0",
             "--terrain", "mix", "--seed", "1", "--which", "avg", "--preset", "fast_sac")
    elif method in ("xmimic", "xmimic2"):
        group = 25 if method == "xmimic2" else 0
        call("-m", "xmimic.evaluate", run, "--reps", "4", "--group", str(group))
    elif method in ("instanttrack", "blinkmimic"):
        # The converter is part of XMimic and loads all weights strictly into
        # the upstream BlinkMimic policy. It also checks held-out actions.
        for dep in ("xmimic", "blinkmimic"):
            if dep != release:
                pins.append(verify(root, dep))
        env["PYTHONPATH"] = os.pathsep.join(map(str, (source / "src", root / "blinkmimic/src")))
        converted = run / "torch"
        if not converted.is_dir() or len(list(converted.glob("ckpt_*.pt"))) != len(list(run.glob("ckpt_*.npz"))):
            call(root / "xmimic/tools/xmimic_to_blink.py", run, converted)
        if method == "blinkmimic":
            blink_batches(converted, call)
        elif launch.get("protocol") == "main":
            call("tools/eval_batch.py", "--run_dir", converted, "--group", "8")
        else:
            call("tools/eval_batch.py", "--run_dir", converted, "--group", "26", "--reps", "4")
        if launch.get("protocol") != "main":
            call("tools/time_to_target.py", converted)
    elif method == "nablamimic":
        env["LAFAN1_G1_DIR"] = str(root / "xmimic/data/lafan1_g1")
        env["MENAGERIE_DIR"] = str(root / "mujoco_menagerie")
        call("-m", "nablapo.cli.eval", run, "--protocol", "lafan1_nominal_origin")
    else:
        raise ValueError(method)
    result = dict(releases=pins, assets=assets, commands=commands, runtime=versions)
    (run / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    evaluate(args.sources.resolve(), args.run.resolve())
