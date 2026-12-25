"""Verify one or more CEM seeds from a common residual checkpoint, without deserializing it."""

import argparse
import json
import math
from pathlib import Path

from verify_mimic_runs import audit_score, finite, require, sha


def audit_pair(data):
    scores = [audit_score(data[key]) for key in ("before", "after")]
    clips = data["clips"]
    require(isinstance(clips, list) and all(isinstance(x, str) and x for x in clips),
            "missing clip names")
    plans = [[r["requested"] for r in data[key]["evaluations"]] for key in ("before", "after")]
    require(plans[0] == plans[1] and len(plans[0]) == len(clips), "evaluation horizons changed")
    return scores


def audit_run(directory, source_hash):
    report = json.loads((directory / "report.json").read_text())
    policy = directory / "policy.jls"
    require(finite(report) and report["reload_matches"] is True, "invalid run or reload check")
    if "engine" in report or "balance" in report:
        require(report.get("engine") in ("native", "mujoco") and type(report.get("balance")) is bool,
                "invalid refinement engine or balance flag")
        require(not report["balance"] or report["method"] == "nablamimic", "unexpected G1 controller")
    require(source_hash == report["source_sha256"], "unexpected starting policy")
    require(policy.stat().st_size and sha(policy) == report["checkpoint_sha256"], "checkpoint mismatch")
    cfg = report["search"]
    require(type(report["seed"]) is int and report["seed"] >= 0 and
            type(report["fps"]) is int and report["fps"] > 0, "invalid seed or frame rate")
    require(all(type(cfg[k]) is int for k in ("generations", "population", "elites")) and
            cfg["generations"] > 0 and 2 <= cfg["elites"] < cfg["population"] and
            0 < cfg["sigma"] <= cfg["limit"], "invalid CEM settings")
    offsets = report["offset_rad"]
    require(len(set(report["joints"])) == len(report["joints"]) == len(offsets) > 0 and
            all(type(x) in (float, int) and abs(x) <= cfg["limit"] for x in offsets),
            "out-of-bounds joint bias")
    before, after = audit_pair(report)
    require(before <= after, "refinement lost the best training candidate")
    if report["test"] is not None:
        audit_pair(report["test"])  # Test scores need not improve.
    previous = before[:2]
    history = report["history"]
    require(len(history) == cfg["generations"], "incomplete generation log")
    for i, step in enumerate(history, 1):
        score = (step["completed"], step["mean_return"])
        require(step["generation"] == i and type(score[0]) is int and
                0 <= score[0] <= len(report["clips"]) and score >= previous and
                step["mean_sigma"] > 0, "invalid CEM progress")
        require(score == previous or score[1] in (step["best_sample_return"], step["center_return"]),
                "updated score does not match a sample or elite mean")
        previous = score
    require(previous[0] == after[0] and math.isclose(previous[1], after[1], abs_tol=1e-12),
            "history does not match final policy")
    return report


def summarize(source, directories):
    require(source.stat().st_size > 0, "empty starting policy")
    source_hash = sha(source)
    runs = [audit_run(directory, source_hash) for directory in directories]
    require(runs and len({r["seed"] for r in runs}) == len(runs), "expected distinct seeds")
    runs.sort(key=lambda r: r["seed"])
    first = runs[0]
    for r in runs[1:]:
        require(r.get("engine", "mujoco") == first.get("engine", "mujoco") and
                r.get("balance", False) == first.get("balance", False), "mixed engines or controllers")
        require(all(r[k] == first[k] for k in ("method", "fps", "search", "joints", "before", "clips"))
                and (r["test"] is None) == (first["test"] is None), "incompatible runs")
        if r["test"] is not None:
            require(all(r["test"][k] == first["test"][k] for k in ("before", "clips")),
                    "incompatible test sets")

    def results(trials):
        table = []
        for i, clip in enumerate(trials[0]["clips"]):
            initial = trials[0]["before"]["evaluations"][i]
            rows = [r["after"]["evaluations"][i] for r in trials]
            table.append(dict(clip=clip, requested=initial["requested"], before_steps=initial["steps"],
                              before_failed=initial["failed"], before_return=initial["normalized_return"],
                              steps=[r["steps"] for r in rows], failed=[r["failed"] for r in rows],
                              returns=[r["normalized_return"] for r in rows],
                              successes=sum(not r["failed"] for r in rows)))
        return table

    metadata = {k: first[k] for k in ("engine", "balance") if k in first}
    return dict(**metadata, method=first["method"], source_sha256=source_hash, fps=first["fps"],
                search=first["search"], seeds=[r["seed"] for r in runs],
                checkpoint_sha256=[r["checkpoint_sha256"] for r in runs], training=results(runs),
                test=results([r["test"] for r in runs]) if first["test"] else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="original policy.jls")
    parser.add_argument("runs", type=Path, nargs="+", help="one output directory per seed")
    args = parser.parse_args()
    print(json.dumps(summarize(args.source, args.runs), allow_nan=False, indent=2))
