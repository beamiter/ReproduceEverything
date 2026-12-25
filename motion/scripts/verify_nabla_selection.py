"""Verify a native NablaMimic replay selection without loading Julia checkpoints.

Pass the training directory, selection directory, G1 XML and validation clips
in replay order. This checks the inputs, scores, ranking and selected file.
Reproducing the trajectories themselves requires running the simulator.
"""

import argparse
import json
from itertools import chain
from pathlib import Path

from verify_mimic_runs import (audit_score, checkpoint_hash, finite, float32, number, require,
                               selection_key, sha)


def schedule(run, report, every, weights):
    """Enumerate the actual source checkpoints, independent of the submitted candidates."""
    require(type(every) is int and every > 0, "invalid replay interval")
    require(weights in ("policy", "online", "both"), "invalid replay weights")
    if weights != "policy":
        cfg = report.get("nabla_update")
        decay = cfg.get("policy_ema") if isinstance(cfg, dict) else None
        require(isinstance(report.get("online"), dict) and number(decay)
                and 0 < decay < 1 and 0 < float32(decay) < 1, "missing paired training run")

    n = report["updates"]
    require(isinstance(report.get("history"), list) and len(report["history"]) == n,
            "training history does not match update count")
    if "snapshots" in report:
        saved = report["snapshots"]
        require(isinstance(saved, dict), "invalid snapshot schedule")
        interval, steps = saved.get("every"), saved.get("iterations")
        require(type(interval) is int and interval > 0 and (every >= n or every % interval == 0)
                and isinstance(steps, list) and len(steps) == (n - 1) // interval
                and all(type(i) is int and i == k * interval for k, i in enumerate(steps, 1)),
                "incompatible snapshot schedule")
    else:
        require(every >= n, "missing intermediate snapshots")
    if report.get("selection") is not None:
        yield 0, "initial", run / "initial.jls"
    names = ("policy", "online") if weights == "both" else (weights,)
    for i in chain(range(every, n, every), (n,)):
        directory = run if i == n else run / "snapshots" / str(i)
        for name in names:
            yield i, name, directory / f"{name}.jls"


def verify(run, out, xml, clips):
    source, result = run / "report.json", out / "selection.json"
    report, data = json.loads(source.read_text()), json.loads(result.read_text())
    require(isinstance(report, dict) and report.get("name") == "nablamimic", "expected a NablaMimic run")
    require(isinstance(data, dict) and finite(data) and data.get("reload_matches") is True,
            "invalid selection or missing reload check")
    engine = report.get("engine", "mujoco")
    require(engine in ("mujoco", "native") and data.get("engine") == "native"
            and data.get("training_engine") == engine, "inconsistent replay engines")
    for key in ("updates", "fps"):
        require(type(report.get(key)) is int and report[key] > 0
                and type(data.get(key)) is int and data[key] == report[key], f"inconsistent {key}")
    require(data.get("report_sha256") == sha(source) and data.get("xml_sha256") == sha(xml),
            "training report or XML hash mismatch")
    inputs = [dict(name=path.name, sha256=sha(path)) for path in clips]
    require(inputs and len({item["sha256"] for item in inputs}) == len(inputs)
            and data.get("clips") == inputs, "missing, duplicate or mismatched replay clips")

    candidates = data.get("candidates")
    require(isinstance(candidates, list) and candidates, "missing replay candidates")
    rank, weights, every = data.get("rank"), data.get("weights"), data.get("every")
    expected = schedule(run, report, every, weights)
    plan, best, best_key = None, None, None
    seen = {}
    for candidate, (i, name, path) in zip(candidates, expected, strict=True):
        require(isinstance(candidate, dict) and type(candidate.get("iteration")) is int
                and candidate["iteration"] == i and candidate.get("weights") == name,
                f"expected {name} at update {i}")
        require(candidate.get("sha256") == checkpoint_hash(path), f"incorrect {name} hash at update {i}")
        score = audit_score(candidate)
        key = selection_key(score, rank)
        rows = candidate["evaluations"]
        horizons = [r["requested"] for r in rows]
        require(len(rows) == len(inputs) and (plan is None or horizons == plan), "replay plan changed")
        plan = horizons
        require(all(r["normalized_return"] <= r["steps"] / r["requested"] + 1e-5 for r in rows),
                "return exceeds the maximum for the executed steps")
        require(seen.setdefault(candidate["sha256"], rows) == rows, "identical checkpoints disagree")
        # On exact ties retain the earlier update and policy before online.
        if best is None or key > best_key:
            best, best_key = candidate, key

    require(type(data.get("best_iteration")) is int and data["best_iteration"] == best["iteration"]
            and data.get("best_weights") == best["weights"], "wrong replay winner")
    require(data.get("checkpoint_sha256") == best["sha256"] == checkpoint_hash(out / "policy.jls"),
            "selected checkpoint does not match the winning candidate")
    return dict(engine="native", training_engine=engine, updates=report["updates"], fps=report["fps"],
                rank=rank, weights=weights, every=every, clip_count=len(inputs), candidate_count=len(candidates),
                best_iteration=best["iteration"], best_weights=best["weights"], checkpoint_sha256=best["sha256"],
                selection_sha256=sha(result), completed=best["completed"], mean_return=best["mean_return"],
                worst_return=best["worst_return"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("xml", type=Path)
    parser.add_argument("clips", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.run, args.out, args.xml, args.clips), allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
