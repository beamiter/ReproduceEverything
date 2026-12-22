"""Supplementary tracking metrics with the original single-replica PyTorch evaluator."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from assets import TORCH_MODEL, XM_MANIFEST, verify_assets
from environment import runtime
from report import check, digest, read
from sources import RELEASES, verify
from study import describe, extract, profile, verify_results

COLUMNS = ("norm_return", "n_failed", "body_pos_cm", "body_ori_deg", "root_pos_cm", "joint_deg",
           "slip_cm_s", "ref_slip_cm_s", "contact_acc", "pen_mm")


def verify_export(run, step, seed):
    """Check the exact weights and normalizers of the policies used in this evaluation."""
    import numpy as np
    import torch

    stem = f"ckpt_{step['iteration']:06}"
    path = run / "torch" / (stem + ".pt")
    npz = run / (stem + ".npz")
    actor = torch.load(path, map_location="cpu", weights_only=True)
    params = actor["pi"]
    checked = set()
    with np.load(npz, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        check(meta["args"]["seed"] == seed and meta["iteration"] == actor["iteration"] == step["iteration"]
              and meta["wall_time"] == actor["wall_time"] and abs(step["seconds"] - actor["wall_time"]) < .002,
              "Converted checkpoint metadata differs")
        for name in z.files:
            if name.startswith(("enc.", "dec.")):
                part, i, key = name.split(".")
                target = f"{part}.{2 * int(i)}"
                if key == "w":
                    value, target = z[name].T, target + ".weight"
                else:
                    check(key == "b", "Unexpected parameter")
                    value, target = z[name], target + ".bias"
            elif name.startswith(("obs_norm.", "goal_norm.")):
                value, target = z[name], name
            else:
                continue
            check(np.array_equal(value, params[target].numpy()), f"Different policy tensor {target}")
            checked.add(target)
    check(checked == set(params) - {"ref_q0", "ref_alpha"}, "Incomplete policy conversion")
    return path, dict(weights_sha256=digest(npz), torch_sha256=digest(path))


def check_exports(root, results):
    """Verify every PyTorch policy against its checkpoint, including normalizers."""
    verify_results(results)
    records = {}
    for name in read(results / "index.json"):
        trial = read(results / name)
        if trial["method"] not in ("instanttrack", "blinkmimic"):
            continue
        run = (root / trial["directory"]).resolve()
        check(run.is_relative_to(root), "Trial outside run directory")
        rows = []
        for point in trial["curve"]:
            _, hashes = verify_export(run, point, trial["seed"])
            rows.append(dict(iteration=point["iteration"], **hashes))
        check(rows[-1]["weights_sha256"] == trial["last_weights_sha256"], "Incorrect final export")
        records[name] = rows
        print(name, len(rows), "exports checked", flush=True)
    check(bool(records), "No PyTorch evaluations in this study")
    result = dict(index_sha256=digest(results / "index.json"), runs=len(records),
                  checkpoints=sum(map(len, records.values())), exports=records)
    (results / "check-exports.json").write_text(json.dumps(result, indent=2) + "\n")


def stats(rows):
    check(bool(rows), "Empty tracking metrics")
    for row in rows:
        r = row["metrics"]
        check(set(r) == set(COLUMNS) and all(math.isfinite(v) for v in r.values()), "Invalid tracking metrics")
        check(isinstance(r["n_failed"], int) and 0 <= r["n_failed"] <= 40 and 0 <= r["contact_acc"] <= 1
              and all(r[k] >= 0 for k in COLUMNS[2:]), "Inconsistent tracking metrics")
    seeds = {r["seed"] for r in rows}
    by_point = {}
    for point in dict.fromkeys(r["point"] for r in rows):
        group = [r for r in rows if r["point"] == point]
        check(len({r["seed"] for r in group}) == len(group) == len(seeds), "Repeated or missing seed")
        by_point[point] = {k: describe(r["metrics"][k] for r in group) for k in COLUMNS}
        by_point[point]["train_s"] = describe(r["seconds"] for r in group)
    return by_point


def select_checkpoint(trial, point):
    """An exact iteration, final policy or the last policy within a training budget."""
    if point == "last":
        return trial["last"]
    if point.endswith("min"):
        seconds = float(point[:-3]) * 60
        check(math.isfinite(seconds) and seconds > 0, "Invalid training budget")
        tol = .0036 if trial["method"] == "instanttrack" else 0.
        return next((r for r in reversed(trial["curve"]) if r["seconds"] <= seconds + tol), None)
    return next((r for r in trial["curve"] if r["iteration"] == int(point)), None)


def verify_quality(data, trials, exports=None):
    """Link the supplementary metrics to the same weights as the scored run."""
    m = data["method"]
    check(m in ("instanttrack", "blinkmimic") and data["clips"] == 40 and data["replicas"] == 1,
          "Wrong supplementary protocol")
    check(data["evaluator"] == dict(RELEASES[m], name=m)
          and data["assets"] == dict(clips_and_meshes=XM_MANIFEST, model=TORCH_MODEL),
          "Mismatched evaluator or assets")
    check(data["by_point"] == stats(data["rows"]), "Wrong supplementary aggregates")
    requested = data.get("requested_trials", [])
    points = data.get("requested_points", [])
    check(bool(requested) and bool(points), "Missing supplementary request manifest")
    pairs = [(r["run"], r["seed"]) for r in requested]
    check(len({seed for _, seed in pairs}) == len(pairs) and len(set(points)) == len(points),
          "Repeated supplementary request")
    expected = {(run, seed, point) for run, seed in pairs for point in points}
    actual = [(r["run"], r["seed"], r["point"]) for r in data["rows"]]
    check(len(actual) == len(set(actual)), "Repeated supplementary evaluation")
    check(set(actual) == expected, "Missing or unexpected supplementary evaluation")
    profiles = set()
    for row in data["rows"]:
        matching = [t for t in trials if t["method"] == m and t["seed"] == row["seed"]
                    and Path(t.get("directory", t["run"])).name == row["run"]
                    and any(r["iteration"] == row["iteration"] and r["seconds"] == row["seconds"]
                            for r in t["curve"])]
        check(len(matching) == 1, "Expected one matching evaluated checkpoint")
        t, = matching
        profiles.add(profile(t))
        expected = select_checkpoint(t, row["point"])
        check(expected and row["iteration"] == expected["iteration"], "Wrong tracking iteration")
        if row["iteration"] == t["last"]["iteration"]:
            check(row["weights_sha256"] == t["last_weights_sha256"], "Wrong final weights in tracking metrics")
        if exports is not None:
            matches = [r for r in exports[t["run"] + ".json"] if r["iteration"] == row["iteration"]]
            check(len(matches) == 1 and all(matches[0][k] == row[k] for k in ("weights_sha256", "torch_sha256")),
                  "Supplementary evaluation used different weights")
    check(len(profiles) == 1, "Mixed training configurations")


def measure(root, runs, out, points):
    trials = [extract(run) for run in runs]
    method = trials[0]["method"]
    check(method in ("instanttrack", "blinkmimic") and len({profile(t) for t in trials}) == 1,
          "Select matching BlinkMimic or InstantTrack runs")
    check(len({t["seed"] for t in trials}) == len(runs), "Supply distinct seeds")
    pin = verify(root, method)
    assets = verify_assets(root, method, evaluation=True)
    env = os.environ.copy()
    versions = runtime(root, method, True, env)
    source = root / method
    env["PYTHONPATH"] = str(source / "src")
    records = {}
    for run, trial in zip(runs, trials, strict=True):
        for point in points:
            step = select_checkpoint(trial, point)
            check(step is not None, f"{run.name} has no evaluated checkpoint {point}")
            path, hashes = verify_export(run, step, trial["seed"])
            check(str(path) not in records, "A checkpoint was selected twice")
            records[str(path)] = dict(run=run.name, seed=trial["seed"], point=point, iteration=step["iteration"],
                                      seconds=step["seconds"], **hashes)
    out.mkdir(parents=True, exist_ok=False)
    subprocess.run([sys.executable, "tools/eval_metrics.py", *records, "--out", str(out / "raw")],
                   cwd=source, env=env, check=True)
    path = out / "raw.json"
    data = read(path)
    check(data.keys() == records.keys(), "Incomplete quality evaluation")
    rows = [dict(r, metrics=data[k]) for k, r in records.items()]
    result = dict(method=method, evaluator=pin, runtime=versions, assets=assets, clips=40, replicas=1,
                  requested_trials=[dict(run=run.name, seed=t["seed"]) for run, t in zip(runs, trials, strict=True)],
                  requested_points=points,
                  raw_sha256=digest(path), rows=rows, by_point=stats(rows))
    verify_quality(result, trials)
    (out / "quality.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def verify_archived_quality(results, trials, exports=None):
    """Verify complete supplementary requests and available conversion evidence."""
    if exports is None and (results / "check-exports.json").is_file():
        evidence = read(results / "check-exports.json")
        check(evidence["index_sha256"] == digest(results / "index.json"), "Stale supplementary conversion evidence")
        exports = evidence["exports"]
    files = sorted(results.glob("quality-*.json"))
    for file in files:
        verify_quality(read(file), trials, exports)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify", type=Path, metavar="STUDY", help="Check quality-*.json in a saved study")
    action.add_argument("--check-exports", type=Path, nargs=2, metavar=("ROOT", "STUDY"),
                        help="Verify all converted PyTorch policies against the original training weights")
    parser.add_argument("sources", type=Path, nargs="?")
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--points", nargs="+", default=["2000", "last"],
                        help="Iterations, time budgets such as 7.8min, or last")
    args = parser.parse_args()
    if args.check_exports:
        if args.sources:
            parser.error("--check-exports only takes a run root and study directory")
        check_exports(*(path.resolve() for path in args.check_exports))
    elif args.verify:
        if args.sources:
            parser.error("--verify only takes a study directory")
        verify_results(args.verify)
        runs = [read(args.verify / name) for name in read(args.verify / "index.json")]
        files = verify_archived_quality(args.verify, runs)
        check(bool(files), "No supplementary results")
        for file in files:
            print(file.name, "verified")
    elif not args.runs:
        parser.error("Supply sources, output directory and one or more trial directories")
    else:
        measure(args.sources.resolve(), [p.resolve() for p in args.runs], args.out.resolve(), args.points)
