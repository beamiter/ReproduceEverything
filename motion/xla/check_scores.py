"""Compare the archived numbers with the pinned authors' scoring code on the raw runs."""
import argparse
from contextlib import redirect_stdout
from functools import lru_cache
import io
import json
import math
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from quality import verify_archived_quality
from report import check, csv_rows, digest, lines, read
from replicas import verify as verify_replicas
from sources import verify
from study import verify_results


@lru_cache(None)
def upstream(sources, method, tool):
    verify(sources, method)
    return runpy.run_path(str(sources / method / "tools" / tool), init_globals={"ROOT": ""})


def compare_event(row, event):
    """Compare a scored event with an upstream (iteration, training minutes) pair."""
    if event is None or row is None:
        check(event is None and row is None, "Threshold coverage differs")
        return
    iteration, minutes = event
    check(iteration == row["iteration"] and math.isclose(minutes * 60, row["seconds"], abs_tol=1e-8),
          f"Expected {event}, got {row}")


def verify_tracking(sources, run, trial):
    method = trial["method"]
    if method.startswith("xmimic"):
        path = run / "eval_jax_r4.csv"
        figures = upstream(sources, "xmimic2", "make_figures.py")
        rows = figures["load_eval"](path)
        first, held = figures["time_to_target"](rows)
        compare_event(trial["first_return"], first)
        compare_event(trial["held_from"], held)
        tool = "xmimic2/tools/make_figures.py"
    elif trial.get("protocol") == "main":
        path = run / "torch/eval.csv"
        comp = upstream(sources, method, "compare.py")
        results = comp["read_eval"](str(path.parent))
        rows = [(it, h * 60, ret, n) for h, ret, n, it in results]
        for key, count in [("first_return", 1), ("held_from", 3), ("held_six", 6)]:
            def passes(ret, n):
                return ret >= .82 and (count == 1 or n == 0)
            it = comp["first"](results, passes, count, field=3)
            compare_event(trial[key], (it, comp["first"](results, passes, count) * 60) if it else None)
        for minutes in (9, 15, 30, 45, 60, 90):
            if minutes <= trial["budget_minutes"]:
                ref = comp["at"](results, minutes / 60)
                actual = [r for r in trial["curve"] if r["seconds"] <= 60 * minutes + .0036]
                check((actual[-1]["iteration"] if actual else None) == (ref[3] if ref else None),
                      "InstantTrack budget selection differs")
        tool = method + "/tools/compare.py"
    else:
        path = run / "torch/eval_r4.csv"
        tool = method + "/tools/time_to_target.py"
        # This CLI parses arguments at module scope. Give it exactly one raw run.
        with patch.object(sys, "argv", [tool, str(path.parent)]), redirect_stdout(io.StringIO()):
            scorer = upstream(sources, method, "time_to_target.py")
        rows, step = scorer["read"](str(path.parent))
        compare_event(trial["first_return"], scorer["first"](rows, .82))
        for k in (3, 6):
            compare_event(trial["held_from" if k == 3 else "held_six"], scorer["stable"](rows, step, .82, k))
    if method == "instanttrack" and "steady_iterations_per_s" in trial:
        report = upstream(sources, method, "make_report.py")
        check(trial["steady_iterations_per_s"] == report["its"](str(run)), "InstantTrack throughput differs")
    for point, (it, minutes, ret, fails) in zip(trial["curve"], rows, strict=True):
        compare_event(point, (it, minutes))
        check(point["score"] == ret and point["failures"] == fails, "Return or failure count differs")
    if "dips" in trial:
        failed = {int(row["iteration"]): set(filter(None, row["failed"].split("|"))) for row in csv_rows(path)}
        for row in trial["dips"]:
            check(failed[row["iteration"]] == set(row["failed"]), "Post-hold motion names differ")
    return path, tool


def verify_velocity(sources, run, trial):
    path = run / "eval.jsonl"
    fig = upstream(sources, "xsoma2", "make_figures.py")
    rows = lines(path)
    seconds = fig["training_seconds"](str(run), rows)
    for row, t, point in zip(rows, seconds, trial["curve"], strict=True):
        row["min"] = t / 60
        check(t == point["seconds"] and row["steps"] == point["steps"] and
              row["rew_tracking_lin_vel"] == point["linear"] and row["rew_tracking_ang_vel"] == point["angular"]
              and all(row[k] == point[k] for k in ("err_v", "err_w", "success")), "XSoma curve differs")
    ref = fig["target_row"](rows)
    start = trial["held_from"]
    check((start["steps"] if start else None) == (ref["steps"] if ref else None), "XSoma threshold differs")
    for minute in (10, 15):
        if trial["budget_minutes"] >= minute:
            expected = fig["value_at"](rows, "steps", minute)
            actual = [r for r in trial["curve"] if r["seconds"] <= minute * 60]
            check((actual[-1]["steps"] if actual else None) == expected, "XSoma budget selection differs")
    return path, "xsoma2/tools/make_figures.py"


def verify_nabla(run, trial):
    path = run / "eval_lafan1_nominal_origin.json"
    records = sorted(read(path)["results"].values(), key=lambda r: r["update"])
    for point, rec in zip(trial["curve"], records, strict=True):
        check((point["iteration"], point["seconds"], point["score"], point["failures"]) ==
              (rec["update"], rec["wall_s"], rec["full_norm_return"], rec["failed_clips"]),
              "NablaMimic nominal-origin score differs")
    return path, "nablapo.cli.eval/lafan1_nominal_origin"


def compare(sources, root, results):
    verify_results(results)
    manifest = read(results / "index.json")
    count = 0
    tools = {}
    for name in manifest:
        trial = read(results / name)
        run = (root / trial["directory"]).resolve()
        check(run.is_relative_to(root), "Trial outside the run directory")
        if trial["method"].startswith("xsoma"):
            path, tool = verify_velocity(sources, run, trial)
        elif trial["method"] == "nablamimic":
            path, tool = verify_nabla(run, trial)
        else:
            path, tool = verify_tracking(sources, run, trial)
        check(digest(path) == trial["evaluation_sha256"], f"Raw evaluation changed for {name}")
        if "evaluation_manifest_sha256" in trial:
            check(digest(run / "evaluation.json") == trial["evaluation_manifest_sha256"],
                  f"Evaluator manifest changed for {name}")
        entry = tools.setdefault(tool, dict(runs=0, checkpoints=0))
        entry["runs"] += 1
        entry["checkpoints"] += trial["checkpoints"]
        count += trial["checkpoints"]
    return dict(index_sha256=digest(results / "index.json"), runs=len(manifest), checkpoints=count, tools=tools)


def verify_checks(results):
    """Verify coverage and links in an archived cross-check without loading a model."""
    verify_results(results)
    index_sha = digest(results / "index.json")
    trials = {name: read(results / name) for name in read(results / "index.json")}
    report = read(results / "check-scores.json")
    checks = sum(t["checkpoints"] for t in trials.values())
    check(report["index_sha256"] == index_sha and
          sum(r["runs"] for r in report["tools"].values()) == report["runs"] == len(trials) and
          sum(r["checkpoints"] for r in report["tools"].values()) == report["checkpoints"] == checks,
          "Stale or incomplete score comparison")
    tracked = {name for name, t in trials.items() if t["method"] in ("instanttrack", "blinkmimic")}
    if tracked:
        data = read(results / "check-exports.json")
        check(data["index_sha256"] == index_sha and set(data["exports"]) == tracked
              and data["runs"] == len(tracked)
              and data["checkpoints"] == sum(trials[name]["checkpoints"] for name in tracked),
              "Stale or incomplete PyTorch conversion check")
        for name, rows in data["exports"].items():
            trial = trials[name]
            check([r["iteration"] for r in rows] == [r["iteration"] for r in trial["curve"]]
                  and all(len(bytes.fromhex(r[k])) == 32 for r in rows for k in ("weights_sha256", "torch_sha256"))
                  and rows[-1]["weights_sha256"] == trial["last_weights_sha256"],
                  "Mismatched conversion check for " + name)
        verify_archived_quality(results, list(trials.values()), data["exports"])
    if (results / "replicas.json").is_file():
        verify_replicas(results, results / "replicas.json")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path, nargs="?")
    p.add_argument("root", type=Path, nargs="?")
    p.add_argument("results", type=Path, nargs="?")
    p.add_argument("--out", type=Path)
    p.add_argument("--verify", type=Path, metavar="STUDY", help="Verify the archived coverage and policy hashes")
    args = p.parse_args()
    if args.verify:
        if args.sources or args.out:
            p.error("--verify only takes a study directory")
        data = verify_checks(args.verify)
        print(f"Verified coverage of {data['checkpoints']} evaluations from {data['runs']} runs")
    else:
        if not args.results:
            p.error("Supply sources, run root and study directory")
        data = compare(args.sources.resolve(), args.root.resolve(), args.results.resolve())
        if args.out:
            args.out.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Matched {data['checkpoints']} release evaluations from {data['runs']} runs")
