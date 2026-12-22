"""Aggregate verified, independent seeds without combining grids or resource budgets."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys
from statistics import mean, median, stdev

from report import check, csv_rows, digest, held, read, validate_curve, validate_lux
from sources import RELEASES


def sample_sd(values):
    # In Python 3.10 statistics.stdev rounds the variance to a float before
    # taking its square root. Retain the exact variance until the final step
    # so the archived 3.11+ tables can be compared without a float tolerance.
    if sys.version_info >= (3, 11):
        return stdev(values)
    from decimal import Decimal, localcontext
    from fractions import Fraction
    from statistics import variance

    v = variance(map(Fraction, values))
    with localcontext() as ctx:
        ctx.prec = 80
        return float((Decimal(v.numerator) / v.denominator).sqrt())


def describe(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return dict(n=len(values), mean=mean(values), median=median(values), min=min(values), max=max(values),
                sample_sd=sample_sd(values) if len(values) > 1 else None)


def crossing(curve, level):
    """Interpolate the first score crossing, never extrapolate before the first measurement."""
    for i, right in enumerate(curve):
        if right["score"] < level:
            continue
        if i == 0 or right["score"] == level:
            return right["seconds"], right["iteration"]
        left = curve[i - 1]
        fraction = (level - left["score"]) / (right["score"] - left["score"])
        return tuple(left[key] + fraction * (right[key] - left[key]) for key in ("seconds", "iteration"))
    return None


def nabla_crossings(group):
    """Published release levels and the extra levels in docs/results/lafan1_v2."""
    result = {}
    for level in (.721, .866, .875, .882, .890, .900, .920, .938):
        times = {t["seed"]: crossing(t["curve"], level) for t in group}
        result[str(level)] = dict(minutes=describe(point[0] / 60 for point in times.values() if point),
                                  updates=describe(point[1] for point in times.values() if point),
                                  misses=[seed for seed, point in times.items() if point is None])
    return result


def stable_zero(curve):
    """First observed zero after the last failure. Never interpolate failure counts."""
    start = None
    for row in curve:
        if row["failures"]:
            start = None
        elif start is None:
            start = row["seconds"]
    return start


def simulation_warnings(log):
    """Count console messages, not affected worlds. Keep solver and capacity limits distinct."""
    training, split, evaluation = log.lower().partition("lux graph lowerings")
    counts = dict(constraint_warnings=log.lower().count("nefc overflow"))
    if split:
        for phase, text in (("train", training), ("eval", evaluation)):
            counts[phase + "_constraint_warnings"] = text.count("nefc overflow")
            counts[phase + "_solver_warnings"] = text.count("solver iterations limit reached")
    return counts


def after_hold(trial):
    start = trial["held_from"]
    return [r for r in trial["curve"] if start and r["iteration"] > start["iteration"]
            and (r["score"] < .82 or r["failures"] > 0)]


def dip_clips(trial, path):
    """Report a motion once per failed checkpoint, even if several replicas failed."""
    clips = {int(r["iteration"]): sorted(filter(None, r["failed"].split("|"))) for r in csv_rows(path)}
    return [dict(iteration=r["iteration"], failed=clips[r["iteration"]]) for r in after_hold(trial)]


def require_inference(trial):
    """Require both deployment measurements on the same GPU and the same exported inputs."""
    batch, single = trial.get("inference"), trial.get("single")
    check(batch and single, f"Missing Julia inference for {trial['run']}")
    for key in ("arrays_sha256", "policy_sha256", "source_sha256"):
        check(re.fullmatch(r"[a-f0-9]{64}", batch.get(key, "")) and batch[key] == single.get(key),
              f"Different or missing {key} for {trial['run']}")
    check(batch.get("device") and batch["device"] == single.get("device"),
          f"Different or missing Julia GPU for {trial['run']}")
    for info in (batch, single):
        check(info.get("platform") in ("cuda", "gpu") and info.get("blas_threads") == 1
              and info.get("julia_threads") == 1 and info.get("calls") == 100 and info.get("cpu_calls") == 15,
              f"Wrong inference timing protocol for {trial['run']}")


def verify_trial(trial):
    method = trial["method"]
    check(method in RELEASES, "Unknown method")
    for key in ("upstream", "evaluated_with"):
        for name, commit in trial.get(key, {}).items():
            check(name in RELEASES and commit == RELEASES[name]["commit"], "Unexpected upstream revision")
    curve = trial["curve"]
    check(len(curve) == trial["checkpoints"], "Wrong checkpoint count")
    validate_curve(curve)
    check(trial["last"] == curve[-1], "Wrong final policy")
    validate_lux(method, trial)
    for key, batch in (("inference", 512), ("single", 1)):
        if key not in trial:
            continue
        info = trial[key]
        check(info["method"] == method and info["backend"] == "gpu" and info["batch"] == batch
              and info["reference_backend"] == "cpu" and 0 <= info["cpu_relative_l2"] < .005
              and 0 < info["p10_ms"] <= info["median_ms"] <= info["p90_ms"] < math.inf
              and 0 < info["cpu_median_ms"] < math.inf
              and math.isclose(info["cpu_to_gpu_ratio"], info["cpu_median_ms"] / info["median_ms"])
              and info["checkpoint_sha256"] == trial["last_weights_sha256"]
              and 0 <= info["relative_l2"] < .005 and 0 <= info["relative_max"] < .01,
              "Incorrect Julia inference check")
    if method.startswith("xsoma"):
        check(trial["episodes_per_checkpoint"] == 2048 and trial["episode_seconds"] == 20, "Wrong XSoma layout")
        if trial.get("protocol") in ("strict", "matched"):
            check(trial["prime"] == 0 and trial["checkpoint_minutes"] == .001
                  and all(r["iteration"] == 25 * i for i, r in enumerate(curve, 1)),
                  "Wrong XSoma comparison grid")
        scores = held(curve, lambda r: r["linear"] >= .95 and r["angular"] >= .8)
    elif method == "nablamimic":
        check(trial["clips"] == 40, "Wrong evaluation set")
        check(set(trial["levels"]) == {"0.721", "0.866", "0.89", "0.938"}, "Incorrect NablaMimic levels")
        check(trial["first_zero"] == next((r for r in curve if not r["failures"]), None), "Wrong first zero")
        for k, expected in trial["levels"].items():
            first = next((r for r in curve if r["score"] >= float(k)), None)
            check(expected == first, "Wrong full-clip threshold crossing")
        return
    else:
        main = method == "instanttrack" and trial.get("protocol") == "main"
        check(trial["clips"] == 40 and trial["replicas"] == (1 if main else 4), "Wrong tracking layout")
        if method in ("instanttrack", "blinkmimic") and trial.get("protocol") in ("main", "fine"):
            check(trial["includes_compile"] is True and
                  0 < trial["compile_s"] <= trial["first_update_s"] <= curve[0]["seconds"] + .002,
                  "Learner compilation time missing from clock")
            check(trial["checkpoint_minutes"] == (3 if main else 0)
                  and trial["iterations"] == curve[-1]["iteration"]
                  and abs(trial["train_s"] - curve[-1]["seconds"]) < .002, "Missing final release checkpoint")
            if not main:
                check([p["iteration"] for p in curve[:-1]] == list(range(100, trial["iterations"], 100)),
                      "Incomplete fine grid")
            if "steady_iterations_per_s" in trial:
                speed = trial["steady_iterations_per_s"]
                check(math.isfinite(speed) and speed > 0, "Invalid learner speed")
        spacing = None if main else 100
        def passed(r):
            return r["score"] >= .82 and r["failures"] == 0
        scores = held(curve, passed, spacing)
        check(held(curve, passed, spacing, count=6)["held_from"] == trial["held_six"], "Wrong six-checkpoint hold")
        first = next((r for r in curve if r["score"] >= .82), None)
        check(first == trial["first_return"], "Wrong first crossing")
        if "dips" in trial:
            failed = after_hold(trial)
            check(len(failed) == len(trial["dips"]), "Missing post-hold evaluation")
            for point, row in zip(failed, trial["dips"], strict=True):
                names = row["failed"]
                check(point["iteration"] == row["iteration"] and names == sorted(set(names))
                      and point["failures"] <= len(names) <= trial["replicas"] * point["failures"],
                      "Inconsistent failed motion list")
    check(all(trial[k] == v for k, v in scores.items()), "Inconsistent held times")


def profile(d):
    return tuple(d.get(k) for k in ("method", "protocol", "budget_minutes", "budget_iterations", "training_njmax",
                                     "checkpoint_minutes", "train_envs", "export_sha256", "recipe_sha256", "device", "jax"))


def aggregate(trials):
    groups = defaultdict(list)
    for t in trials:
        verify_trial(t)
        groups[profile(t)].append(t)
    out = []
    for group in groups.values():
        group.sort(key=lambda t: t["seed"])
        n = len(group)
        seeds = [t["seed"] for t in group]
        check(len(set(seeds)) == n, f"Duplicate seeds in {profile(group[0])}")
        check(len(set(t["evaluation_sha256"] for t in group)) == n, "Duplicate evaluation artifacts")
        kind = group[0]["method"]
        stats = dict(method=kind, seeds=seeds, runs=n, checkpoints=sum(t["checkpoints"] for t in group))
        if group[0].get("protocol"):
            stats["protocol"] = group[0]["protocol"]
        if stats.get("protocol") in ("main", "fine"):
            stats.update(replicas=group[0]["replicas"], includes_compile=True)
            stats["compile_s"] = describe(t["compile_s"] for t in group)
            stats["ms_per_update"] = describe(1000 * t["train_s"] / t["iterations"] for t in group)
            if kind == "instanttrack":
                stats["steady_iterations_per_s"] = describe(t.get("steady_iterations_per_s") for t in group)
            # InstantTrack tools/compare.py and make_report.py tolerate 1e-6 h
            # of rounding. The last policy can fall just outside the budget.
            budgets = ((9, 15, 30, 45, 60, 90) if stats["protocol"] == "main" else
                       (3.1, 4.5, 7.8) if kind == "blinkmimic" else ())
            for minutes in budgets:
                if group[0].get("budget_minutes") and minutes > group[0]["budget_minutes"]:
                    continue
                tol = .0036 if kind == "instanttrack" else 0.
                rows = [next((r for r in reversed(t["curve"]) if r["seconds"] <= minutes*60 + tol), None)
                        for t in group]
                stats[f"at_{minutes}min"] = {k: describe(r[k] for r in rows if r)
                                            for k in ("seconds", "score", "failures")}
        for k in ("device", "train_envs", "checkpoint_minutes", "budget_minutes", "budget_iterations",
                  "training_njmax", "prime", "recipe_sha256"):
            if k in group[0]:
                stats[k] = group[0][k]
        for k in ("constraint_warnings", "train_constraint_warnings", "eval_constraint_warnings",
                  "train_solver_warnings", "eval_solver_warnings"):
            if all(k in t for t in group):
                stats[k] = sum(t[k] for t in group)
        for key in ("inference", "single"):
            checks = [t[key] for t in group if key in t]
            if checks:
                stats[key] = {k: describe(r[k] for r in checks)
                              for k in ("relative_l2", "relative_max", "median_ms", "cpu_median_ms", "cpu_to_gpu_ratio")}
        for k in ("score", "failures", "err_v", "err_w", "success", "linear", "angular"):
            if k in group[0]["last"]:
                stats["last_" + k] = describe(t["last"][k] for t in group)
        if "iterations" in group[0]:
            stats["training_s"] = describe(t["train_s"] for t in group)
            stats["iterations_per_s"] = describe(t["iterations"] / t["train_s"] for t in group)
            if kind.startswith("xmimic"):
                # The release table measures throughput up to the last scored checkpoint.
                stats["evaluated_iterations_per_s"] = describe(t["last"]["iteration"] / t["last"]["seconds"]
                                                              for t in group)
        if kind == "nablamimic":
            for k in group[0]["levels"]:
                stats["time_to_" + k + "_s"] = describe((t["levels"][k] or {}).get("seconds") for t in group)
            stats["first_zero_s"] = describe((t["first_zero"] or {}).get("seconds") for t in group)
            stats["sustained_zero_s"] = describe(stable_zero(t["curve"]) for t in group)
            stats["interpolated"] = nabla_crossings(group)
            stats["peak_score"] = describe(max(r["score"] for r in t["curve"]) for t in group)
        else:
            for k in ("held_from", "sustained_from", "first_return", "held_six"):
                if k in group[0]:
                    stats[k + "_s"] = describe((t[k] or {}).get("seconds") for t in group)
            stats["misses"] = [t["seed"] for t in group if t["held_from"] is None]
            stats["later_dips"] = sum(t["later_dips"] or 0 for t in group)
            stats["seeds_with_dips"] = [t["seed"] for t in group if t["later_dips"]]
            if kind.startswith("xsoma"):
                stats["held_env_steps"] = describe(t["held_from"]["steps"] for t in group if t["held_from"])
                stats["last_fall_rate"] = describe(1 - t["last"]["success"] for t in group)
                # tools/make_figures.py::value_at takes the last policy no later
                # than the budget. Training usually ends just after 15 minutes.
                for minutes in (10, 15):
                    if group[0].get("budget_minutes", 0) >= minutes:
                        rows = [next((r for r in reversed(t["curve"]) if r["seconds"] <= minutes * 60), None)
                                for t in group]
                        stats[f"at_{minutes}min"] = {k: describe(r[k] for r in rows if r)
                                                    for k in ("seconds", "err_v", "err_w", "success", "linear", "angular")}
                stats["min_success_after_15s"] = describe(
                    min((r["success"] for r in t["curve"] if r["seconds"] >= 15), default=None)
                    for t in group)
                if kind == "xsoma2":
                    stats["sustained_misses"] = [t["seed"] for t in group if t["sustained_from"] is None]
                    stats["sustained_env_steps"] = describe(
                        t["sustained_from"]["steps"] for t in group if t["sustained_from"])
                    for k in ("held", "sustained"):
                        stats[k + "_plus_pre_s"] = describe(
                            t[k + "_from"]["seconds"] + t["pre_runtime_s"] for t in group if t[k + "_from"])
        out.append(stats)
    return out


def trial_name(run, root=None):
    """Keep campaigns with identical seed directory names distinct in one archive."""
    relative = run.resolve().relative_to(root.resolve()) if root else Path(run.name)
    check(bool(relative.parts) and ".." not in relative.parts, "Expected a trial below the study root")
    return "--".join(relative.parts), relative.as_posix()


def extract(run, root=None):
    trial = read(run / "summary.json")
    method = trial["method"]
    verify_trial(trial)
    if method.startswith("xsoma"):
        path = run / "eval.jsonl"
        weights = sorted((run / "ckpt").glob("*.npz"))[-1]
    elif method == "nablamimic":
        path = run / "eval_lafan1_nominal_origin.json"
        weights = sorted((run / "ckpt").glob("actor_*.npz"))[-1]
    else:
        if trial.get("protocol") in ("main", "fine"):
            check(digest(run / "clock.json") == trial["clock_sha256"], "Stale training clock")
        if trial.get("protocol") == "main":
            path = run / "torch/eval.csv"
        else:
            path = run / ("torch/eval_r4.csv" if method in ("blinkmimic", "instanttrack") else "eval_jax_r4.csv")
        weights = sorted(run.glob("ckpt_*.npz"))[-1]
    check(digest(path) == trial["evaluation_sha256"], "Stale evaluation hash")
    if "replicas" in trial:
        trial["dips"] = dip_clips(trial, path)
    check(digest(weights) == trial["last_weights_sha256"], "Stale policy hash")
    check(digest(run / "lux.json") == trial["lux_sha256"], "Stale Lux audit hash")
    trial["run"], trial["directory"] = trial_name(run, root)
    for name in ("evaluation", "launch"):
        f = run / (name + ".json")
        if f.is_file():
            audit = read(f)
            # evaluation_sha256 belongs to the evaluator's raw CSV/JSON(L).
            # Keep the invocation manifest separate from those measurements.
            trial["evaluation_manifest_sha256" if name == "evaluation" else "launch_sha256"] = digest(f)
            if "runtime" in audit:
                trial[name + "_runtime"] = audit["runtime"]
            if "releases" in audit:
                trial["evaluated_with"] = {r["name"]: r["commit"] for r in audit["releases"]}
    for name in ("inference", "single"):
        f = run / "policy" / (name + ".json")
        if f.is_file():
            result = read(f)
            check(result["checkpoint_sha256"] == trial["last_weights_sha256"], "Mismatched inference policy")
            trial[name] = result
    checks = [trial[key] for key in ("inference", "single") if "arrays_sha256" in trial.get(key, {})]
    if checks:
        arrays = digest(run / "policy/arrays.bin")
        meta = digest(run / "policy/policy.json")
        check(all(c["arrays_sha256"] == arrays and c["policy_sha256"] == meta for c in checks),
              "Changed Julia policy inputs or metadata")
    f = run / "console.log"
    if f.is_file():
        log = f.read_text(errors="replace")
        match = re.search(r"^Lux on (.+?) via Reactant / XLA", log, re.MULTILINE)
        if match:
            check(trial["device"] in (match[1], "cuda:0"), "Mixed hardware identifiers")
            trial["device"] = match[1]
        trial.update(simulation_warnings(log))
        trial["console_sha256"] = digest(f)
    return trial


def save(out, trials):
    summaries = aggregate(trials)
    names = [t["run"] + ".json" for t in trials]
    check(len(names) == len(set(names)) and all(
        Path(name).name == name and name not in {"index.json", "metrics.json"} for name in names),
        "Duplicate, reserved or invalid trial name. Use --root to distinguish nested runs")
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for trial, name in zip(trials, names, strict=True):
        (out / name).write_text(json.dumps(trial, indent=2, allow_nan=False) + "\n")
        files[name] = digest(out / name)
    (out / "metrics.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")
    (out / "index.json").write_text(json.dumps(files, indent=2) + "\n")
    return summaries


def verify_results(path, *, inference=False):
    """Recompute the tables offline, without model weights, GPU or Python packages."""
    manifest = read(path / "index.json")
    check(bool(manifest), "Empty trial set")
    trials = []
    for filename, sha in manifest.items():
        check(Path(filename).name == filename and filename.endswith(".json"), "Invalid result filename")
        check(digest(path / filename) == sha, "Changed trial file: " + filename)
        trial = read(path / filename)
        check(trial["run"] + ".json" == filename, "Mismatched trial name")
        if inference:
            require_inference(trial)
        if "directory" in trial:
            relative = Path(trial["directory"])
            check(not relative.is_absolute() and ".." not in relative.parts
                  and "--".join(relative.parts) == trial["run"], "Invalid trial directory")
        trials.append(trial)
    summaries = aggregate(trials)
    check(read(path / "metrics.json") == summaries, "Study table differs from per-seed results")
    return summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path, help="Check a saved study using its JSON files only")
    p.add_argument("--require-inference", action="store_true",
                   help="Also require paired Julia GPU and CPU timings for batches of 1 and 512 in every trial")
    p.add_argument("--root", type=Path, help="Name nested trials relative to this directory with --out")
    p.add_argument("runs", nargs="*", type=Path)
    args = p.parse_args()
    if args.require_inference and not args.verify:
        p.error("--require-inference needs --verify")
    if bool(args.out) != bool(args.runs) or (args.root and not args.out):
        p.error("Provide trial directories and optional --root with --out only")
    if args.verify:
        summaries = verify_results(args.verify, inference=args.require_inference)
    else:
        summaries = save(args.out, [extract(run, args.root) for run in args.runs])
    for s in summaries:
        print(s["method"], s["seeds"], s.get("held_from_s", s.get("first_zero_s")))
