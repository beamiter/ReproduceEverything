"""Audit the four recorded replicas of each InstantTrack and BlinkMimic policy."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

from report import check, csv_rows, digest, held, read, torch_layout, validate_torch_point
from study import after_hold, describe, profile, verify_results


def load_trials(study):
    verify_results(study)
    trials = {}
    for name in read(study / "index.json"):
        t = read(study / name)
        if t["method"] in ("instanttrack", "blinkmimic") and t["replicas"] == 4:
            trials[name] = t
    check(bool(trials), "No four-replica PyTorch trials")
    return trials


def collect(root, trials):
    """Keep each slot's unrounded return and failed clip indices, in evaluator order."""
    clips = None
    runs = {}
    for name, t in trials.items():
        path = (root / t["directory"] / "torch").resolve()
        check(path.is_relative_to(root), "Trial outside root")
        csv = path / "eval_r4.csv"
        check(digest(csv) == t["evaluation_sha256"], "Raw evaluation changed for " + name)
        rows = sorted(csv_rows(csv), key=lambda r: int(r["iteration"]))
        groups = torch_layout(t["method"], [p["iteration"] for p in t["curve"]])
        points = []
        source = hashlib.sha256()
        for row, point in zip(rows, t["curve"], strict=True):
            it = point["iteration"]
            check(int(row["iteration"]) == it and float(row["train_wall_h"]) * 3600 == point["seconds"],
                  "Checkpoint or training time differs")
            data = (path / f"ckpt_{it:06}_eval_r4.json").read_bytes()
            source.update(hashlib.sha256(data).digest())
            raw = json.loads(data)
            validate_torch_point(raw, row, groups[it], 4)
            names = raw["layout"]["motion"]["names"]
            if clips is None:
                clips = names
            check(names == clips, "Different motion set or order")
            points.append(dict(iteration=it, scores=[r["norm_return"] for r in raw["reps"]],
                               failed=[[clips.index(c) for c in r["failed"]] for r in raw["reps"]]))
        runs[name] = dict(raw_sha256=source.hexdigest(), points=points)
    return dict(clips=clips, runs=runs)


def slot_hold(curve, points, slot):
    """Score one fixed slot across a run. This is a diagnostic, not a separate simulation."""
    rows = [dict(iteration=p["iteration"], seconds=p["seconds"], score=round(row["scores"][slot], 6),
                 failures=len(row["failed"][slot])) for p, row in zip(curve, points, strict=True)]
    result = held(rows, lambda r: r["score"] >= .82 and r["failures"] == 0, spacing=100)
    return result["held_from"]


def check_points(t, points, clips):
    check([p["iteration"] for p in t["curve"]] == [r["iteration"] for r in points],
          "Wrong checkpoint coverage")
    dips = {r["iteration"]: r["failed"] for r in t["dips"]}
    for p, row in zip(t["curve"], points, strict=True):
        scores, failed = row["scores"], row["failed"]
        check(len(scores) == len(failed) == 4 and all(math.isfinite(v) for v in scores)
              and round(sum(scores) / 4, 6) == p["score"], "Inconsistent replica returns")
        check(all(len(ids) == len(set(ids)) and all(type(i) is int and 0 <= i < len(clips) for i in ids)
                  for ids in failed) and sum(map(len, failed)) == p["failures"] * 4,
              "Inconsistent replica failures")
        if p["iteration"] in dips:
            check(dips[p["iteration"]] == sorted({clips[i] for ids in failed for i in ids}),
                  "Post-hold failed motions differ")


def counts(points, clips):
    """A checkpoint can have several failed clips and several failed replicas."""
    histogram = [0] * 5
    episodes = Counter()
    for row in points:
        histogram[sum(bool(ids) for ids in row["failed"])] += 1
        episodes.update(clips[i] for ids in row["failed"] for i in ids)
    return dict(checkpoints=len(points), failed_replicas_histogram=histogram, failed_episodes=sum(episodes.values()),
                failed_by_clip=dict(episodes.most_common()))


def summarize(trials, data):
    clips, runs = data["clips"], data["runs"]
    check(len(clips) == len(set(clips)) == 40 and set(runs) == set(trials), "Wrong motion or trial coverage")
    groups = defaultdict(list)
    for name, t in trials.items():
        check(re.fullmatch(r"[a-f0-9]{64}", runs[name]["raw_sha256"]), "Invalid raw digest")
        check_points(t, runs[name]["points"], clips)
        groups[profile(t)].append((t, runs[name]["points"]))
    summaries = []
    for group in groups.values():
        group.sort(key=lambda item: item[0]["seed"])
        first = group[0][0]
        above, dips, final, holds = [], [], [], []
        for t, points in group:
            failures = {p["iteration"] for p in after_hold(t)}
            for p, row in zip(t["curve"], points, strict=True):
                if p["score"] >= .82:
                    above.append(row)
                if p["iteration"] in failures:
                    dips.append(row)
            final.append(points[-1])
            slots = [slot_hold(t["curve"], points, slot) for slot in range(4)]
            holds.append(dict(seed=t["seed"], official_s=(t["held_from"] or {}).get("seconds"),
                              fixed_slot_s=[(h or {}).get("seconds") for h in slots]))
        summaries.append(dict(method=first["method"], protocol=first["protocol"],
                              recipe_sha256=first["recipe_sha256"], checkpoints=sum(len(rows) for _, rows in group),
                              above_target=counts(above, clips), dips=counts(dips, clips), last=counts(final, clips),
                              holds=holds, official_s=describe(h["official_s"] for h in holds),
                              fixed_slot_s=[describe(h["fixed_slot_s"][i] for h in holds) for i in range(4)]))
    return summaries


def evidence_digest(data):
    evidence = [data["clips"], data["runs"]]
    return hashlib.sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify(study, path, root=None):
    trials = load_trials(study)
    data = read(path)
    check(data["index_sha256"] == digest(study / "index.json"), "Stale study index")
    check(data["evidence_sha256"] == evidence_digest(data), "Replica evidence changed")
    check(data["groups"] == summarize(trials, data), "Replica summary differs")
    if root is not None:
        raw = collect(root, trials)
        check(all(raw[k] == data[k] for k in raw), "Raw replica evidence differs")
    return data["groups"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Verified study with an index.json")
    parser.add_argument("--root", type=Path, help="Also check the raw evaluation files")
    parser.add_argument("--plot", type=Path, help="Plot InstantTrack fine-grid replica failures (requires Matplotlib)")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--verify", type=Path)
    args = parser.parse_args()
    root = args.root.resolve() if args.root else None
    if args.out:
        if root is None:
            parser.error("--out requires --root")
        trials = load_trials(args.study)
        data = collect(root, trials)
        groups = summarize(trials, data)
        data = dict(index_sha256=digest(args.study / "index.json"), evidence_sha256=evidence_digest(data),
                    groups=groups, **data)
        args.out.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    else:
        groups = verify(args.study, args.verify, root)
    if args.plot:
        from curves import replica_plot
        replica_plot(args.plot, load_trials(args.study), read(args.verify or args.out)["runs"])
    for group in groups:
        print(group["method"], group["protocol"], len(group["holds"]), "seeds,", group["checkpoints"],
              "checkpoints, final failures:", group["last"]["failed_episodes"])
