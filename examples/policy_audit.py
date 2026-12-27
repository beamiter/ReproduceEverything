#!/usr/bin/env python3
"""Recompute published policy metrics from checked-in evidence, without a simulator."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean
import struct
import sys
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tdmpc2.validation import scratch, walking


def require(ok, context):
    if not ok:
        raise ValueError(context)


def check(record, context, **expected):
    for key, value in expected.items():
        actual = record[key]
        if type(value) is float:
            ok = type(actual) in (int, float) and math.isclose(actual, value, abs_tol=1e-12, rel_tol=1e-12)
        else:
            ok = type(value) is type(actual) and value == actual
        require(ok, f"{context} / {key} expected {value!r}, found {actual!r}")


def read(path):
    return json.loads(path.read_bytes())


def indexed(rows, seeds, label):
    result = {row["seed"]: row for row in rows}
    require(all(type(k) is int for k in result) and len(result) == len(rows)
            and set(result) == set(seeds), f"{label} has duplicate, missing or unexpected seeds")
    return result


def playground(directory):
    data = read(directory/"evaluation.json")
    reference = read(directory/"upstream.json")
    check(data, "Playground", duration_s=6, mujoco=reference["mujoco"])
    robots = {"go1", "g1", "t1", "apollo", "bh", "leap_reorient"}
    require(set(data["results"]) == set(reference["runs"]) == robots, "Playground robot set")
    upright = reached = final = 0
    errors = []
    for name, result in data["results"].items():
        hand = name == "leap_reorient"
        tasks = ({axis+turn for axis in "xyz" for turn in ("90", "minus90")} if hand else
                 {"straight", "turn", "sidestep"})
        runs, upstream = result["runs"], reference["runs"][name]
        require(set(runs) == set(upstream) == tasks, f"Playground {name} tasks")
        error = result["max_abs_error"]["network"]
        require(0 <= error < 1e-5, f"{name} network error")
        errors.append(error)
        for task, row in runs.items():
            label = f"{name} {task}"
            if hand:
                check(row, label, reached=row["first_hit_s"] is not None,
                      final_success=not row["dropped"] and row["final_rad"] < 0.1)
                check(upstream[task], label, reached=row["reached"], dropped=row["dropped"],
                      final_success=row["final_success"])
                reached += row["reached"]
                final += row["final_success"]
            else:
                check(row, label, upright=upstream[task]["upright"], yaw_error=row["turn"] - 4*row["cmd"][2])
                upright += row["upright"]
    return dict(locomotion_runs=15, upright=upright, hand_runs=6, reached=reached,
                final_success=final, max_network_error=max(errors))


def tee(x, y, angle):
    """World-space corners of two disjoint rectangles, in counterclockwise order."""
    c, s = math.cos(angle), math.sin(angle)
    for w, lo, hi in ((60, 0, 30), (15, 30, 120)):
        yield [(x+c*u-s*v, y+s*u+c*v) for u, v in ((-w, lo), (w, lo), (w, hi), (-w, hi))]


PUSHT_GOAL = tuple(tee(256, 256, math.pi/4))


def intersection_area(points, rectangle):
    # Clip against the four directed edges of the target in world coordinates.
    for (x, y), (u, v) in zip(rectangle, rectangle[1:] + rectangle[:1]):
        if not points:
            return 0.
        a, b = points[-1]
        prev = (u-x)*(b-y) - (v-y)*(a-x)
        clipped = []
        for p, q in points:
            side = (u-x)*(q-y) - (v-y)*(p-x)
            if (side < 0) != (prev < 0):
                t = prev / (prev-side)
                clipped.append((a+t*(p-a), b+t*(q-b)))
            if side >= 0:
                clipped.append((p, q))
            a, b, prev = p, q, side
        points = clipped
    return abs(sum(a*q-b*p for (a, b), (p, q) in zip(points, points[1:]+points[:1]))) / 2


def pusht_overlap(x, y, angle):
    area = sum(intersection_area(part, target) for part in tee(x, y, angle) for target in PUSHT_GOAL)
    return min(1., area/6300)


def pusht_pair(trace, row, ref, seed):
    label = f"PushT {seed}"
    values = trace["overlaps"]
    n = len(values)
    require(isinstance(values, list) and 0 < n <= 300 and
            len(trace["poses"]) == n+1 and len(trace["targets"]) == n, label)
    for key, width in (("poses", 5), ("targets", 2)):
        require(all(isinstance(v, list) and len(v) == width and
                    all(type(x) in (int, float) and math.isfinite(x) for x in v) for v in trace[key]),
                f"{label} invalid {key}")
    require(all(type(v) in (int, float) and 0 <= v <= 1 for v in values)
            and all(v <= 0.95 for v in values[:-1]) and (n == 300 or values[-1] > 0.95),
            f"{label} coverage or termination")
    # Pose zero precedes the first action and is never included in the score.
    max_error = 0.
    for step, (pose, overlap) in enumerate(zip(trace["poses"][1:], values), 1):
        error = abs(pusht_overlap(*pose[2:])-overlap)
        require(error <= 1e-12, f"{label} step {step} overlap differs from pose")
        max_error = max(max_error, error)
    best = max(values)
    score = min(1., best/0.95)
    for source in (row, trace):
        check(source, label, seed=seed, steps=n, score=score, best=best, success=best > 0.95)
    steps, value, success = ref["steps"], ref["score"], ref["success"]
    # The archived upstream run has summary rows only. A score of 1 can also
    # mean exactly 95% overlap at the horizon, so the reverse implication fails.
    require(type(steps) is int and 1 <= steps <= 300 and type(success) is bool and
            type(value) in (float, int) and 0 <= value <= 1 and
            (value == 1 if success else steps == 300), f"{label} invalid Python summary")
    return dict(seed=seed, score_delta=row["score"]-value, step_delta=n-steps,
                julia=dict(steps=n, score=row["score"], success=row["success"], best=best,
                           peak_step=values.index(best)+1, max_overlap_error=max_error,
                           poses=trace["poses"], targets=trace["targets"], overlaps=values),
                python=dict(steps=steps, score=value, success=success))


def pusht(directory, *, pairs=False):
    summary = read(directory/"evaluation.json")
    seeds = range(100000, 100050)
    julia = indexed(summary["episodes"], seeds, "PushT Julia")
    python = indexed(read(directory/"python.json"), seeds, "PushT Python")
    with ZipFile(directory/"trajectories.zip") as archive:
        require(sorted(archive.namelist()) == [f"{seed}.json" for seed in seeds], "PushT archive entries")
        episodes = [pusht_pair(json.loads(archive.read(f"{s}.json")), julia[s], python[s], s) for s in seeds]
    mean = fmean(r["score"] for r in julia.values())
    successes = sum(r["success"] for r in julia.values())
    check(summary, "PushT", count=len(seeds), success=successes, mean_score=mean, max_steps=300)
    gaps = [abs(e["score_delta"]) for e in episodes]
    metrics = dict(n=len(seeds), verified_steps=sum(r["steps"] for r in julia.values()),
                   julia_success=successes, julia_mean=mean,
                   python_success=sum(r["success"] for r in python.values()),
                   python_mean=fmean(r["score"] for r in python.values()),
                   mean_absolute_difference=fmean(gaps), max_absolute_difference=max(gaps),
                   different_outcomes=[s for s in seeds if julia[s]["success"] != python[s]["success"]])
    check(read(directory/"comparison.json"), "PushT comparison", **metrics)
    if not pairs:
        return metrics
    outcomes = dict(both=0, julia_only=0, python_only=0, neither=0)
    classes = {(True, True): "both", (True, False): "julia_only",
               (False, True): "python_only", (False, False): "neither"}
    for episode in episodes:
        outcome = classes[episode["julia"]["success"], episode["python"]["success"]]
        episode["outcome"] = outcome
        outcomes[outcome] += 1
    return dict(schema="pusht-pairs/v1", python_frames=False, metrics=metrics, outcomes=outcomes,
                max_overlap_error=max(e["julia"]["max_overlap_error"] for e in episodes),
                pairs=episodes)


def print_pusht(result):
    totals = result["outcomes"]
    print("Julia overlaps checked from poses. Python summaries only. Deltas = Julia - Python.")
    print(f"Both succeeded {totals['both']}, Julia only {totals['julia_only']}, "
          f"Python only {totals['python_only']}, neither {totals['neither']}")
    print("Seed    Julia      Python     Score delta   J/P steps   J peak@step    Outcome")
    for e in result["pairs"]:
        j, p = e["julia"], e["python"]
        print(f"{e['seed']}  {j['score']:.7f}  {p['score']:.7f}  {e['score_delta']:+.9f}   "
              f"{j['steps']:3}/{p['steps']:3}     {j['best']:8.4%}@{j['peak_step']:3}   {e['outcome']}")


def handoff_frames(raw, label):
    # Julia writes 23 pose coordinates, 14 controls and the reward per column.
    require(len(raw) == 301*38*4, f"{label} frame count")
    frames = list(struct.iter_unpack("<38f", raw))
    require(not any(frames[0][23:]) and all(all(map(math.isfinite, frame)) for frame in frames),
            f"{label} invalid pose, control or reward")
    return frames


def handoff(directory):
    rows = indexed(read(directory/"evaluation.json"), range(1000, 1100), "ACT")
    digest = sha256((directory/"policy.zip").read_bytes()).hexdigest()
    check(read(directory/"generalization.json"), "ACT policy", policy_sha256=digest)
    with ZipFile(directory/"trajectories.zip") as archive:
        require(sorted(archive.namelist()) == sorted(f"scratch/{s}.f32" for s in rows), "ACT archive entries")
        for seed, row in rows.items():
            label = f"ACT {seed}"
            frames = handoff_frames(archive.read(f"scratch/{seed}.f32"), label)
            rewards = [f[-1] for f in frames]
            require(all(x in range(5) for x in rewards), label)
            held = row["hold_steps"]
            require(type(held) is int and 0 <= held <= 300 and
                    all(f[-1] == 4 and f[18] >= 0.1 for f in frames[len(frames)-held:]), f"{label} final hold")
            check(row, label, steps=300, total=int(sum(rewards)), peak=int(max(rewards)),
                  first_success=rewards.index(4) if 4 in rewards else 0,
                  success=4 in rewards, left_hold=held >= 10)
    metrics = dict(episodes=len(rows), verified_steps=sum(r["steps"] for r in rows.values()),
                   successes=sum(r["success"] for r in rows.values()),
                   left_holds=sum(r["left_hold"] for r in rows.values()))
    check(read(directory/"verified.json"), "ACT verification", **metrics)
    return metrics


def selection(directory):
    data = read(directory/"selection.json")
    candidates = data["rows"]
    require(sorted(r["updates"] for r in candidates) == [500, 1000], "TD candidates")
    for row in candidates:
        trials = indexed(row["trials"], range(101, 117), "TD selection")
        check(row, f"TD {row['updates']}", score=fmean(t["score"] for t in trials.values()),
              success=sum(t["success"] for t in trials.values()))
    best = max(candidates, key=lambda r: (r["success"], r["score"]))
    check(data, "TD checkpoint", selected=best["updates"])
    check(best, "TD checkpoint", sha256=sha256((directory/"gait.tdm").read_bytes()).hexdigest())
    return data["selected"]


def walker_group(rows, summary, seeds, label):
    indexed(rows, seeds, label)
    for row in rows:
        require(all(math.isfinite(x) for x in row.values() if type(x) is float)
                and 0 <= row["stable_fraction"] <= 1 and 0 <= row["tail_stable_fraction"] <= 1
                and type(row["falls"]) is int and row["falls"] >= 0,
                f"{label} seed {row['seed']} invalid walker metrics")
        end = (row["tail_stable_fraction"] >= walking.FRACTION and
               row["final_height_m"] >= walking.HEIGHT and row["final_vertical"] >= walking.VERTICAL)
        speed = row["distance_m"] / ((walking.STEPS-walking.WARMUP)*walking.DT)
        success = walking.walk_success(row["falls"], row["stable_fraction"], end, speed,
                                       row["tail_speed_m_s"], row["lead_changes"], row["tail_lead_changes"])
        context = f"{label} seed {row['seed']}"
        check(row, context, tail_stable=end, speed_m_s=speed, walk_success=success)
        for key, limit in (("observation_error", 1e-9), ("pose_error", 1e-9),
                           ("reward_error", 1e-10), ("return_error", 1e-8)):
            require(0 <= row[key] <= limit, f"{context} {key}")
    stats = walking.summarize(rows)
    check(summary, label, **stats)
    return {k: stats[k] for k in ("episodes", "falls", "walk_successes", "mean_score", "mean_speed_m_s")}


def walker(directory):
    checkpoints = {k: (directory/f"{k}.walk").read_bytes() for k in ("initial", "trained")}
    digests = {k: sha256(data).hexdigest() for k, data in checkpoints.items()}
    # The TD deployment copies four rise options from the trained WALKJL01 policy.
    rise = read(directory/"td/rise.json")
    require([len(option) for option in rise] == [18, 24, 12, 12], "TD rise dimensions")
    header = b"WALKJL01" + struct.pack("<66d", *(x for option in rise for x in option))
    require(checkpoints["trained"].startswith(header), "TD rise parameters differ from trained.walk")
    output = {"selected_updates": selection(directory/"td")}
    for split in ("primary", "fresh"):
        output[split] = {}
        for td in (False, True):
            path = (directory/"td" if td else directory)/f"{split}.json"
            data = read(path)
            groups = {"td"} if td else set(digests)
            config = walking.settings()
            if not td:
                config["contact_sample_s"] = walking.DT/2
                check(data, str(path), split=split, policy_sha256=digests)
                check(data["declared_budget_per_episode"], str(path), **scratch.BUDGET)
            check(data, str(path), replayed=True, settings=config)
            require(set(data["groups"]) == {r["group"] for r in data["episodes"]} == groups,
                    f"{path} unexpected policy groups")
            for name, summary in data["groups"].items():
                rows = [r for r in data["episodes"] if r["group"] == name]
                output[split][name] = walker_group(rows, summary, scratch.SPLITS[split], f"{split} {name}")
    return output


def audit():
    return dict(playground=playground(ROOT/"playground/results"), pusht=pusht(ROOT/"pusht/results"),
                act=handoff(ROOT/"act/results/handoff"), tdmpc2=walker(ROOT/"tdmpc2/results/scratch"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print machine-readable metrics")
    parser.add_argument("--pusht-pairs", action="store_true",
                        help="only audit PushT, include paired results and Julia traces in JSON")
    args = parser.parse_args()
    try:
        result = pusht(ROOT/"pusht/results", pairs=True) if args.pusht_pairs else audit()
    except (ValueError, OSError, KeyError, TypeError, IndexError, OverflowError, BadZipFile, struct.error) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.pusht_pairs:
        return print_pusht(result)
    p, t, a, w = (result[k] for k in ("playground", "pusht", "act", "tdmpc2"))
    print("Checked archived results offline")
    print(f"Playground    upright {p['upright']}/{p['locomotion_runs']}   hand reached "
          f"{p['reached']}/{p['hand_runs']}   final success {p['final_success']}/{p['hand_runs']}")
    print(f"PushT         success {t['julia_success']}/{t['n']}   mean score {t['julia_mean']:.6f}   "
          f"mean absolute gap to Python {t['mean_absolute_difference']:.6f}")
    print(f"BimanualACT   success {a['successes']}/{a['episodes']}   left holds {a['left_holds']}/{a['episodes']}")
    print(f"Walker        TD checkpoint selected at {w['selected_updates']} updates")
    for split in ("primary", "fresh"):
        for group, r in w[split].items():
            print(f"  {split:8} {group:8}   walking {r['walk_successes']:3}/{r['episodes']:<3}   "
                  f"falls {r['falls']:3}   score {r['mean_score']:7.2f}   speed {r['mean_speed_m_s']:5.2f} m/s")


if __name__ == "__main__":
    main()
