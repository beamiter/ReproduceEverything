#!/usr/bin/env python3
"""Recompute published policy metrics from checked-in evidence, without a simulator."""

import argparse
from collections import deque
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean, median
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


def pusht_hold(values, threshold, steps):
    """Scan recorded post-action overlaps, with no padding at early termination."""
    require(type(threshold) in (float, int) and 0 <= threshold <= 1, "overlap must be in [0, 1]")
    require(type(steps) is int and 1 <= steps <= 300, "hold steps must be in [1, 300]")
    require(1 <= len(values) <= 300 and all(type(v) in (float, int) and 0 <= v <= 1 for v in values),
            "invalid PushT overlaps")
    first_hit = first_hold = best_start = best_floor = last_floor = None
    tail = longest = 0
    minima = deque()
    for t, value in enumerate(values, 1):
        tail = tail+1 if value > threshold else 0
        longest = max(tail, longest)
        if tail and first_hit is None:
            first_hit = t
        if tail == steps and first_hold is None:
            first_hold = t

        # The deque holds increasing values. Its front is the current window minimum.
        while minima and minima[0][0] <= t-steps:
            minima.popleft()
        while minima and minima[-1][1] >= value:
            minima.pop()
        minima.append((t, value))
        if t >= steps:
            last_floor = minima[0][1]
            if best_floor is None or last_floor > best_floor:
                best_floor, best_start = last_floor, t-steps+1

    group = ("short" if last_floor is None else "tail" if tail >= steps else
             "earlier" if first_hold else "brief" if first_hit else "missed")
    return dict(first_hit=first_hit, first_hold=first_hold, longest=longest, tail=tail,
                best_start=best_start, best_floor=best_floor, last_floor=last_floor, group=group)


def pusht(directory, *, pairs=False, overlap=None, hold_steps=None):
    analyze_hold = overlap is not None or hold_steps is not None
    require(pairs or not analyze_hold, "overlap and hold steps require --pusht-pairs")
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
    report = dict(schema="pusht-pairs/v1", python_frames=False, metrics=metrics, outcomes=outcomes,
                  max_overlap_error=max(e["julia"]["max_overlap_error"] for e in episodes),
                  pairs=episodes)
    if analyze_hold:
        threshold = .9 if overlap is None else overlap
        steps = 10 if hold_steps is None else hold_steps
        groups = dict(tail=0, earlier=0, brief=0, missed=0, short=0)
        rows = []
        for e in episodes:
            row = pusht_hold(e["julia"]["overlaps"], threshold, steps)
            groups[row["group"]] += 1
            rows.append(dict(seed=e["seed"], early_stop=e["julia"]["steps"] < 300, **row))
        report["hold"] = dict(threshold=threshold, steps=steps, groups=groups,
                              early_stops=sum(r["early_stop"] for r in rows),
                              reached=sum(r["first_hit"] is not None for r in rows), episodes=rows)
    return report


def print_pusht(result):
    totals = result["outcomes"]
    print("Julia overlaps checked from poses. Python summaries only. Deltas = Julia - Python.")
    print(f"Both succeeded {totals['both']}, Julia only {totals['julia_only']}, "
          f"Python only {totals['python_only']}, neither {totals['neither']}")
    if "hold" in result:
        h = result["hold"]
        g = h["groups"]
        print(f"Recorded Julia frames only. Overlap > {h['threshold']} for {h['steps']} consecutive steps.")
        print(f"{h['early_stops']} stopped before step 300 on >95% coverage (*). Later steps are unobserved.")
        print(f"Reached {h['reached']}, held {g['tail']+g['earlier']}, held at end {g['tail']}, "
              f"too short for a full window {g['short']}.")
        print("Seed    First hit   First hold end   Longest   Tail   Best start   Best floor   Last floor   Group")
        for r in h["episodes"]:
            floors = ["-" if x is None else f"{x:.6f}" for x in (r["best_floor"], r["last_floor"])]
            print(f"{r['seed']}  {r['first_hit'] or '-':>9}   {r['first_hold'] or '-':>14}   {r['longest']:7}   "
                  f"{r['tail']:4}   {r['best_start'] or '-':>10}   {floors[0]:>10}   {floors[1]:>10}   "
                  f"{r['group']}{'*' if r['early_stop'] else ''}")
        return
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


ACT_MODES = ("once", "reobserve")
ACT_SEEDS = range(8000, 8050)
ACT_EVENTS = ROOT/"act/test/recovery_events.json"


def contact_steps(changes, label):
    """Expand one-based, inclusive score and independent contact transitions."""
    require(type(changes) is list and changes, f"{label} missing events")
    result = []
    previous = None
    for event in changes:
        require(type(event) is list and len(event) == 3, f"{label} invalid event")
        step, score, grip = event
        require(type(step) is int and len(result) < step <= 300 and
                (previous is not None or step == 1), f"{label} event order")
        require(type(score) is int and 0 <= score <= 4 and type(grip) is bool and
                (not grip or score == 4), f"{label} invalid score or grip")
        require(previous != (score, grip), f"{label} redundant event")
        if previous is not None:
            result.extend([previous] * (step - len(result) - 1))
        previous = (score, grip)
        result.append(previous)
    result.extend([previous] * (300-len(result)))
    return result


def at_deadline(steps, deadline):
    """Count only a streak ending at the requested decision, even after an earlier grip."""
    require(type(deadline) is int and 1 <= deadline <= len(steps), "invalid deadline")
    scores = [score for score, _ in steps[:deadline]]
    held = 0
    for _, grip in reversed(steps[:deadline]):
        if not grip:
            break
        held += 1
    return dict(steps=deadline, peak=max(scores), total=sum(scores), success=4 in scores,
                first_success=scores.index(4)+1 if 4 in scores else 0,
                score_now=scores[-1], hold_steps=held, left_hold=held >= 10)


def check_recovery_pair(pair, record, frames, expanded):
    seed = pair["seed"]
    label = f"ACT recovery {seed}"
    check(record, label, seed=seed, after_step=30, offset=pair["offset"], replanned=pair["replanned"])
    a, b = (frames[m] for m in ACT_MODES)
    require(a[:31] == b[:31], f"{label} unequal prefix")
    first = next((i for i in range(31, 301) if a[i][23:37] != b[i][23:37]), None)
    check(pair, label, first_change=first)
    axis = seed % 2
    direction = .03 if a[0][16+axis] < (.1, .5)[axis] else -.03
    require(pair["offset"][axis] == direction, f"{label} offset direction")
    for mode, track in frames.items():
        context = f"{label} {mode}"
        # Positions include one dynamics step after the displacement.
        for j, shift in enumerate(pair["offset"]):
            delta = track[31][16+j] - track[30][16+j]
            require(abs(delta-shift) < 1e-6, f"{context} displacement")
        for i, (score, grip) in enumerate(expanded[mode], 1):
            require(track[i][-1] == score, f"{context} score at {i}")
            require(not grip or track[i][18] >= .1, f"{context} grip height at {i}")
        stats = at_deadline(expanded[mode], 300)
        del stats["score_now"]
        check(record[mode], context, seed=seed, **stats)


def recovery(report, directory=None, *, reference=None):
    """Verify a MuJoCo event reference, optionally against the original paired archive."""
    check(report, "ACT recovery", schema="act-recovery/v1", steps=300, after_step=30, step_seconds=.02)
    pairs = indexed(report["episodes"], ACT_SEEDS, "ACT recovery")
    # Finger contacts are absent from the Float32 action/pose traces. For
    # external replays, compare every event with the recorded physics run.
    expected = indexed(reference["episodes"], ACT_SEEDS, "ACT reference") if reference is not None else None
    policy = sha256((ROOT/"act/results/handoff/policy.zip").read_bytes()).hexdigest()
    data = {}
    for seed in ACT_SEEDS:
        pair = pairs[seed]
        label = f"ACT recovery {seed}"
        offset, change = pair["offset"], pair["first_change"]
        require(isinstance(offset, list) and len(offset) == 2 and
                all(type(x) in (float, int) for x in offset) and abs(offset[seed % 2]) == .03
                and offset[1-seed % 2] == 0, f"{label} offset")
        require(type(pair["replanned"]) is bool and (change is None or
                (type(change) is int and 31 <= change <= 300 and pair["replanned"])), f"{label} change")
        data[seed] = {m: contact_steps(pair[m], f"{label} {m}") for m in ACT_MODES}
        prefix = change-1 if change is not None else 300
        require(data[seed]["once"][:prefix] == data[seed]["reobserve"][:prefix], f"{label} event prefix")
        if expected is not None:
            for mode in ACT_MODES:
                require(pair[mode] == expected[seed][mode], f"{label} {mode} replay events differ")

    summary = report["summary"]
    check(summary, "ACT recovery", pairs=len(pairs), verified_steps=len(pairs)*600, policy_sha256=policy,
          changed_actions=sum(row["first_change"] is not None for row in pairs.values()))
    final = {mode: [at_deadline(row[mode], 300) for row in data.values()] for mode in ACT_MODES}
    for key in ("success", "left_hold"):
        flags = [(x[key], y[key]) for x, y in zip(final["once"], final["reobserve"])]
        check(summary[key], f"ACT recovery {key}", gained=flags.count((False, True)),
              lost=flags.count((True, False)))
        for mode in ACT_MODES:
            check(summary[mode], mode, **{key: sum(row[key] for row in final[mode])})

    if directory is not None:
        records = indexed(read(directory/"evaluation.json"), ACT_SEEDS, "ACT results")
        require(read(directory/"verified.json") == summary, "ACT recovery verification mismatch")
        digest = sha256()
        with ZipFile(directory/"trajectories.zip") as archive:
            expected = sorted(f"{mode}/{seed}.f32" for seed in pairs for mode in ACT_MODES)
            require(sorted(archive.namelist()) == expected, "ACT recovery archive entries")
            for seed in ACT_SEEDS:
                check(records[seed], f"ACT recovery {seed}", policy_sha=policy)
                frames = {}
                for mode in ACT_MODES:
                    raw = archive.read(f"{mode}/{seed}.f32")
                    digest.update(raw)
                    frames[mode] = handoff_frames(raw, f"ACT recovery {seed} {mode}")
                check_recovery_pair(pairs[seed], records[seed], frames, data[seed])
        check(report, "ACT recovery", traces_sha256=digest.hexdigest())
    return summary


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


WALKER_FIELDS = ("score", "distance_m", "speed_m_s", "tail_speed_m_s", "stable_fraction",
                 "tail_stable_fraction", "lead_changes", "tail_lead_changes", "falls",
                 "final_height_m", "final_vertical", "walk_success")


def walker_pair(split, seed, ppo, td):
    """Compare two archived evaluations. Positive differences favor TD on that metric."""
    score = td["score"] - ppo["score"]
    speed = td["speed_m_s"] - ppo["speed_m_s"]
    return dict(split=split, seed=seed, ppo={k: ppo[k] for k in WALKER_FIELDS},
                td={k: td[k] for k in WALKER_FIELDS}, score_delta=score, speed_delta_m_s=speed,
                reversal=(score < 0 < speed or speed < 0 < score))


def walker_comparison(pairs, min_speed):
    """Only tighten the speed floor. All other published walking criteria still apply."""
    def passes(row):
        return row["walk_success"] and min(row["speed_m_s"], row["tail_speed_m_s"]) >= min_speed

    flags = [(passes(p["ppo"]), passes(p["td"])) for p in pairs]
    scores = [p["score_delta"] for p in pairs]
    speeds = [p["speed_delta_m_s"] for p in pairs]
    return dict(episodes=len(pairs), mean_score_delta=fmean(scores), median_score_delta=median(scores),
                mean_speed_delta_m_s=fmean(speeds), median_speed_delta_m_s=median(speeds),
                higher_td_score=sum(x > 0 for x in scores), faster_td=sum(x > 0 for x in speeds),
                reversal_seeds=[p["seed"] for p in pairs if p["reversal"]],
                both=flags.count((True, True)), ppo_only=flags.count((True, False)),
                td_only=flags.count((False, True)), neither=flags.count((False, False)))


def print_walker_comparison(report):
    print("Paired physical initial states. One training run per policy. Deltas = TD minus PPO.")
    print("Walking success with a minimum speed of", report["min_speed_m_s"], "m/s in both windows")
    print("split       n   both   PPO only   TD only   neither    mean score gap   mean speed gap (m/s)")
    for split, row in report["splits"].items():
        print(f"{split:8} {row['episodes']:4} {row['both']:6} {row['ppo_only']:10} "
              f"{row['td_only']:9} {row['neither']:9} {row['mean_score_delta']:17.4f} "
              f"{row['mean_speed_delta_m_s']:22.4f}")
    for split, row in report["splits"].items():
        print(f"{split} opposite score and speed rankings:", *row["reversal_seeds"] or ["none"])


def walker_group(rows, summary, seeds, label):
    indexed(rows, seeds, label)
    for row in rows:
        require(all(math.isfinite(x) for x in row.values() if type(x) is float)
                and all(type(row[k]) in (int, float) for k in WALKER_FIELDS if k != "walk_success")
                and all(type(row[k]) is int and 0 <= row[k] < n for k, n in (
                    ("lead_changes", walking.STEPS-walking.WARMUP), ("tail_lead_changes", walking.TAIL)))
                and 0 <= row["score"] <= 1000 + 1e-8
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


def walker(directory, *, pairs=False, min_speed=walking.SPEED):
    require(type(min_speed) in (float, int) and math.isfinite(min_speed) and min_speed >= walking.SPEED,
            f"minimum speed must be finite and at least {walking.SPEED} m/s")
    checkpoints = {k: (directory/f"{k}.walk").read_bytes() for k in ("initial", "trained")}
    digests = {k: sha256(data).hexdigest() for k, data in checkpoints.items()}
    # The TD deployment copies four rise options from the trained WALKJL01 policy.
    rise = read(directory/"td/rise.json")
    require([len(option) for option in rise] == [18, 24, 12, 12], "TD rise dimensions")
    header = b"WALKJL01" + struct.pack("<66d", *(x for option in rise for x in option))
    require(checkpoints["trained"].startswith(header), "TD rise parameters differ from trained.walk")
    output = {"selected_updates": selection(directory/"td")}
    comparisons, episodes = {}, []
    for split in ("primary", "fresh"):
        output[split] = {}
        policies = {}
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
                if pairs and name != "initial":
                    policies[name] = {r["seed"]: r for r in rows}
        if pairs:
            matched = [walker_pair(split, seed, policies["trained"][seed], policies["td"][seed])
                       for seed in scratch.SPLITS[split]]
            episodes.extend(matched)
            comparisons[split] = walker_comparison(matched, min_speed)
    if pairs:
        return dict(schema="walker-pairs/v1", selected_updates=output["selected_updates"],
                    min_speed_m_s=min_speed, splits=comparisons, pairs=episodes)
    return output


def audit():
    return dict(playground=playground(ROOT/"playground/results"), pusht=pusht(ROOT/"pusht/results"),
                act=handoff(ROOT/"act/results/handoff"), tdmpc2=walker(ROOT/"tdmpc2/results/scratch"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print machine-readable metrics")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pusht-pairs", action="store_true",
                        help="only audit PushT, include paired results and Julia traces in JSON")
    modes.add_argument("--act-pairs", nargs="?", const=ACT_EVENTS, type=Path, metavar="EVENTS",
                       help="check disturbed ACT pairs against the archived trajectories and a replay reference")
    modes.add_argument("--walker-pairs", action="store_true",
                       help="compare residual PPO and transferred TD-MPC2 by Walker evaluation seed")
    parser.add_argument("--min-speed", type=float, metavar="M/S",
                        help="tighten both Walker speed thresholds to at least 0.5 m/s")
    parser.add_argument("--overlap", type=float, metavar="RATIO",
                        help="analyze Julia PushT holds strictly above this ratio (0 to 1, default 0.9)")
    parser.add_argument("--hold-steps", type=int, metavar="K",
                        help="analyze Julia PushT holds for K consecutive recorded steps (1 to 300, default 10)")
    parser.add_argument("--deadline", type=int, help="ACT decision cutoff for the text summary (1 to 300)")
    args = parser.parse_args()
    if args.min_speed is not None and not args.walker_pairs:
        parser.error("--min-speed requires --walker-pairs")
    if (args.overlap is not None or args.hold_steps is not None) and not args.pusht_pairs:
        parser.error("--overlap and --hold-steps require --pusht-pairs")
    if args.deadline is not None and (not args.act_pairs or args.json or not 1 <= args.deadline <= 300):
        parser.error("--deadline requires --act-pairs in text mode and a step from 1 to 300")
    try:
        if args.walker_pairs:
            result = walker(ROOT/"tdmpc2/results/scratch", pairs=True,
                            min_speed=walking.SPEED if args.min_speed is None else args.min_speed)
        elif args.act_pairs:
            result = read(args.act_pairs)
            reference = read(ACT_EVENTS) if args.act_pairs != ACT_EVENTS else None
            recovery(result, ROOT/"act/results/recovery", reference=reference)
        elif args.pusht_pairs:
            result = pusht(ROOT/"pusht/results", pairs=True, overlap=args.overlap, hold_steps=args.hold_steps)
        else:
            result = audit()
    except (ValueError, OSError, KeyError, TypeError, IndexError, OverflowError, BadZipFile, struct.error) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.walker_pairs:
        return print_walker_comparison(result)
    if args.pusht_pairs:
        return print_pusht(result)
    if args.act_pairs:
        print("step  mode         ever_4  now_4  left_only  last_10  episodes")
        for t in ([args.deadline] if args.deadline else [270, 271, 278, 287, 300]):
            for mode in ACT_MODES:
                rows = [at_deadline(contact_steps(p[mode], mode), t) for p in result["episodes"]]
                print(f"{t:4}  {mode:10} {sum(r['success'] for r in rows):7} "
                      f"{sum(r['score_now']==4 for r in rows):6} {sum(r['hold_steps']>0 for r in rows):10} "
                      f"{sum(r['left_hold'] for r in rows):8} {len(rows):9}")
        return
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
