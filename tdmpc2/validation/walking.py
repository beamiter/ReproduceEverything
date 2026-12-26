"""Audit 500-decision walker-walk trajectories, independently of Julia and PyTorch.

    python validation/walking.py runs/prior_500 runs/full_500 --replay
    python validation/walking.py --group baseline='runs/prior_500/single-walker-walk-*.json' \
        --group new=runs/walking --json runs/walking.json --csv runs/walking.csv

Only --replay needs NumPy and dm_control. The thresholds below are diagnostics
for this project. They do not change Control Suite's walk reward or episode.
"""
import argparse
import csv
from glob import glob
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import fmean

STEPS, WARMUP, TAIL = 500, 60, 100
DT = 0.05  # Each action covers two 25 ms DMControl steps.
HEIGHT, VERTICAL = 1.0, 0.75
LOW, TIPPED = 0.8, 0.5
PERSIST = 5
LEAD, RATE, SPEED, FRACTION = 0.10, 1.0, 0.5, 0.95
MAX_PACE, PACE_STEPS, CLEARANCE = 2.0, 10, 0.01


def _validate(ep):
    if ep["task"] != "walker-walk" or ep["steps"] != STEPS:
        raise ValueError("Expected one full walker-walk trajectory")
    if type(ep["seed"]) is not int or not 0 <= ep["seed"] < 2**32:
        raise ValueError("Expected a UInt32 seed")
    for key, rows, width in (("observations", STEPS+1, 24), ("poses", STEPS+1, 35),
                             ("actions", STEPS, 6)):
        values = ep[key]
        if len(values) != rows or any(len(row) != width or not all(map(isfinite, row))
                                     for row in values):
            raise ValueError(f"Bad {key}, expected finite {rows} x {width}")
    if any(abs(v) > 1 for a in ep["actions"] for v in a):
        raise ValueError("Action outside [-1,1]")
    if len(ep["rewards"]) != STEPS or not all(0 <= r <= 2+1e-10 for r in ep["rewards"]):
        raise ValueError("Bad rewards")
    if not abs(fsum(ep["rewards"])-ep["score"]) <= 1e-8:
        raise ValueError("Score does not match recorded rewards")
    for obs, p in zip(ep["observations"], ep["poses"]):
        # The torso is a vertical capsule with 0.3 m half-length. The planar
        # walker rotates around Y, hence torso matrix xx == zz.
        if abs(obs[14]-(p[1]+p[3])/2) > 1e-8 or abs(obs[0]-(p[3]-p[1])/0.6) > 1e-8:
            raise ValueError("Torso pose does not match observations")


def _falls(stable, down):
    """Count persistent low/tipped episodes, including a failed initial rise."""
    fallen = False
    streak = 0
    events = []
    for step in range(WARMUP+1, STEPS+1):
        streak = streak+1 if (stable if fallen else down)[step] else 0
        if streak == PERSIST:
            fallen = not fallen
            streak = 0
            if fallen:
                events.append(step-PERSIST+1)
    return events


def _alternations(poses, stable, start):
    """Count changes of the front foot, with a dead band to suppress jitter.

    The metric is a kinematic proxy for gait. It does not infer foot contacts.
    A gap in stable posture breaks the sequence, so rolling cannot add steps
    merely by reversing orientation between two stable stretches.
    """
    previous = changes = 0
    for i in range(start+1, STEPS+1):
        if not stable[i]:
            previous = 0
            continue
        # Torso, right thigh/shin/foot, left thigh/shin/foot. Each capsule
        # stores x,z at the two ends of its central line followed by radius.
        p = poses[i]
        gap = (p[15]+p[17]-p[30]-p[32])/2
        if abs(gap) >= LEAD:
            front = 1 if gap > 0 else -1
            changes += front == -previous
            previous = front
    return changes


def both_feet_clear(p):
    """A conservative flight proxy at one sampled frame, independent of gait.

    For a capsule the lowest point is min(endpoint z) minus its radius.
    Right and left feet occupy slots 3 and 6 (zero based). The plane is z=0.
    Count both feet clear only beyond a 1 cm margin. Near-ground flight and
    events shorter than the 50 ms sampling period can be missed. This does
    not imply that no other body part is touching the ground.
    """
    return all(min(p[j+1], p[j+3])-p[j+4] > CLEARANCE for j in (15, 30))


def posture(ep):
    obs = ep["observations"]
    stable = [o[14] >= HEIGHT and o[0] >= VERTICAL for o in obs]
    down = [o[14] < LOW or o[0] < TIPPED for o in obs]
    return stable, _falls(stable, down)


def walk_success(falls, fraction, end_stable, speed, tail_speed, swaps, end_swaps):
    """Apply the same gait thresholds to traces and archived episode metrics."""
    return (falls == 0 and fraction >= FRACTION and end_stable and
            min(speed, tail_speed) >= SPEED and swaps/((STEPS-WARMUP)*DT) >= RATE and
            end_swaps/(TAIL*DT) >= RATE)


def measure(ep):
    """Use post-action samples 61..500, with a second window over 401..500."""
    _validate(ep)
    obs, poses = ep["observations"], ep["poses"]
    stable, events = posture(ep)
    falls, first = len(events), events[0] if events else None
    x = [(p[0]+p[2])/2 for p in poses]
    distance = x[-1]-x[WARMUP]
    duration = (STEPS-WARMUP)*DT
    speed = distance/duration
    tail_speed = (x[-1]-x[-TAIL-1])/(TAIL*DT)
    frac, tail = fmean(stable[WARMUP+1:]), fmean(stable[-TAIL:])
    end_stable = tail >= FRACTION and stable[-1]
    swaps = _alternations(poses, stable, WARMUP)
    end_swaps = _alternations(poses, stable, STEPS-TAIL)
    # Independent 0.5 s windows after the initial rise reduce the effect of
    # torso oscillations within a step. Pace and clearance are descriptive
    # statistics and never change the pre-defined walk success criterion.
    speeds = [(x[i]-x[i-PACE_STEPS])/(PACE_STEPS*DT)
              for i in range(WARMUP+PACE_STEPS, STEPS+1, PACE_STEPS)]
    pace = fmean(SPEED <= v <= MAX_PACE for v in speeds)
    clear = fmean(both_feet_clear(p) for p in poses[WARMUP+1:])
    success = walk_success(falls, frac, end_stable, speed, tail_speed, swaps, end_swaps)
    return dict(seed=ep["seed"], score=ep["score"], falls=falls, first_fall_step=first,
                stable_fraction=frac, tail_stable_fraction=tail, tail_stable=end_stable,
                mean_height_m=fmean(o[14] for o in obs[WARMUP+1:]),
                mean_vertical=fmean(o[0] for o in obs[WARMUP+1:]),
                final_height_m=obs[-1][14], final_vertical=obs[-1][0],
                distance_m=distance, speed_m_s=speed, tail_speed_m_s=tail_speed,
                pace_fraction=pace, both_feet_clear_fraction=clear,
                lead_changes=swaps, tail_lead_changes=end_swaps, walk_success=success)


def replay_environment(seed):
    """Require native ±1 bounds before replaying executed MuJoCo controls."""
    import numpy as np
    from dm_control import suite

    # step! records actual Float64 controls applied at the actuators. Running
    # them through a second action_scale wrapper would recompute (u+1)-1.
    # That can change the final bit, which matters in long contact sequences.
    env = suite.load("walker", "walk", task_kwargs={"random": seed})
    spec = env.action_spec()
    if not (spec.shape == (6,) and spec.dtype == np.float64 and
            np.all(np.asarray(spec.minimum) == -1.) and np.all(np.asarray(spec.maximum) == 1.)):
        env.close()
        raise ValueError("Expected six native Float64 controls bounded by [-1, 1]")
    return env


def _contact_mask(pairs, floor, right, left):
    """Each foot counts once even if both ends of its capsule contact the floor."""
    mask = 0
    for a, b in pairs:
        if a == floor or b == floor:
            body = b if a == floor else a
            mask |= 1 if body == right else 2 if body == left else 4
    return mask


def _contact_metrics(masks):
    """Sampled contacts, not support forces. Never change the walk criterion."""
    previous = exchanges = 0
    for mask in masks:
        if mask & 4:  # A non-foot hit interrupts the single-foot sequence.
            previous = 0
        elif mask in (1, 2):
            exchanges += previous not in (0, mask)
            previous = mask
    return dict(flight_fraction=fmean(m == 0 for m in masks),
                right_only_fraction=fmean(m == 1 for m in masks),
                left_only_fraction=fmean(m == 2 for m in masks),
                double_contact_fraction=fmean(m == 3 for m in masks),
                nonfoot_contact_fraction=fmean(bool(m & 4) for m in masks),
                single_foot_exchanges=exchanges)


def replay(ep, *, contacts=False):
    """Replay executed controls and check every observation, capsule and reward."""
    import numpy as np

    env = replay_environment(ep["seed"])
    obs_error = pose_error = reward_error = total = 0.0
    try:
        if abs(2*env.control_timestep()-DT) > 1e-12:
            raise ValueError("Unexpected control timestep")
        step = env.reset()
        model, data = env.physics.model, env.physics.data
        if contacts:
            ids = [model.name2id(name, "geom") for name in ("floor", "right_foot", "left_foot")]
            masks = []
        for i in range(STEPS+1):
            if i:
                a = np.asarray(ep["actions"][i-1], dtype=np.float64)
                reward = 0.
                for _ in range(2):
                    step = env.step(a)
                    reward += step.reward
                    if contacts and i > WARMUP:
                        masks.append(_contact_mask(data.contact.geom, *ids))
                if not np.array_equal(data.ctrl, a):
                    raise ValueError(f"MuJoCo control changed at decision {i}")
                total += reward
                reward_error = max(reward_error, abs(reward-ep["rewards"][i-1]))
            obs = np.concatenate([np.asarray(v).ravel() for v in step.observation.values()])
            center = data.geom_xpos[1:, (0, 2)]
            delta = model.geom_size[1:, 1:2] * data.geom_xmat[1:, (2, 8)]
            pose = np.column_stack((center-delta, center+delta, model.geom_size[1:, 0])).ravel()
            if step.last() != (i == STEPS) or not np.isfinite(np.r_[obs, pose, total]).all():
                raise ValueError(f"Unexpected simulation state at decision {i}")
            obs_error = max(obs_error, float(np.max(np.abs(obs-ep["observations"][i]))))
            pose_error = max(pose_error, float(np.max(np.abs(pose-ep["poses"][i]))))
    finally:
        env.close()
    result = dict(observation_error=obs_error, pose_error=pose_error,
                  reward_error=float(reward_error), return_error=float(abs(total-ep["score"])))
    if contacts:
        result.update(_contact_metrics(masks))
    if max(obs_error, pose_error) > 1e-9 or reward_error > 1e-10 or result["return_error"] > 1e-8:
        raise ValueError(f"Control Suite replay discrepancy {result}")
    return result


def summarize(rows):
    result = dict(episodes=len(rows), seeds=sorted(r["seed"] for r in rows),
                  falls=sum(r["falls"] for r in rows),
                  no_fall_episodes=sum(r["falls"] == 0 for r in rows),
                  tail_stable_episodes=sum(r["tail_stable"] for r in rows),
                  walk_successes=sum(r["walk_success"] for r in rows))
    for key in ("score", "stable_fraction", "tail_stable_fraction", "distance_m", "speed_m_s",
                "tail_speed_m_s", "lead_changes", "tail_lead_changes", "pace_fraction",
                "both_feet_clear_fraction"):
        result["mean_"+key] = fmean(r[key] for r in rows)
    for key in ("observation_error", "pose_error", "reward_error", "return_error"):
        if key in rows[0]:
            result["max_"+key] = max(r[key] for r in rows)
    for key in ("flight_fraction", "right_only_fraction", "left_only_fraction",
                "double_contact_fraction", "nonfoot_contact_fraction", "single_foot_exchanges"):
        if key in rows[0]:
            result["mean_"+key] = fmean(r[key] for r in rows)
    return result


def _inputs(pattern):
    path = Path(pattern)
    if path.is_dir():
        paths = sorted(path.glob("*.json"))
    else:
        paths = [path] if path.is_file() else sorted(map(Path, glob(pattern)))
    found = False
    for file in paths:
        ep = json.loads(file.read_text())
        if not isinstance(ep, dict) or ep.get("task") != "walker-walk":
            if path.is_file():
                raise ValueError(f"Expected walker-walk data in {file}")
            continue
        found = True
        yield file, ep
    if not found:
        raise ValueError(f"No walker-walk episodes found in {pattern}")


def iter_episodes(inputs):
    seen = set()
    for label, pattern in inputs:
        for path, ep in _inputs(pattern):
            name = label or ep["model"]+"/"+ep["mode"]
            if not label and ep["mode"] == "mppi":
                cfg = ep["config"]
                name += f"-{cfg['samples']}x{cfg['iterations']}"
            key = (name, ep["seed"])
            if key in seen:
                raise ValueError(f"Duplicate group and seed {key}, use separate --group labels")
            seen.add(key)
            yield name, path, ep


def settings():
    return dict(step_s=DT, steps=STEPS, warmup=WARMUP, tail=TAIL,
                min_height_m=HEIGHT, min_vertical=VERTICAL, fall_height_m=LOW,
                fall_vertical=TIPPED, persistence=PERSIST, min_lead_m=LEAD,
                min_changes_s=RATE, min_speed_m_s=SPEED, min_stable_fraction=FRACTION,
                max_pace_m_s=MAX_PACE, pace_window_steps=PACE_STEPS,
                min_foot_clearance_m=CLEARANCE)


def evaluate(inputs, do_replay=False):
    return evaluate_episodes(iter_episodes(inputs), do_replay)


def evaluate_episodes(episodes, do_replay=False, *, contacts=False):
    rows = []
    for name, path, ep in episodes:
        try:
            row = dict(group=name, **measure(ep))
            if do_replay:
                row.update(replay(ep, contacts=contacts))
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{path}: {error}") from error
        rows.append(row)
    rows.sort(key=lambda r: (r["group"], r["seed"]))
    names = sorted({r["group"] for r in rows})
    return dict(replayed=do_replay,
                replay_controls=("Executed Float64 MuJoCo controls with native [-1, 1] bounds, "
                                 "replayed directly in dm_control without rescaling."
                                 if do_replay else None),
                settings=settings(),
                groups={name: summarize([r for r in rows if r["group"] == name]) for name in names},
                episodes=rows)


def parse_inputs(parser):
    parser.add_argument("inputs", nargs="*", help="Episode JSONs, glob patterns or directories")
    parser.add_argument("--group", action="append", default=[], metavar="NAME=PATH")
    args = parser.parse_args()
    inputs = [(None, p) for p in args.inputs]
    for item in args.group:
        name, _, pattern = item.partition("=")
        if not name or not pattern:
            parser.error("Use --group NAME=PATH")
        inputs.append((name, pattern))
    if not inputs:
        parser.error("Provide at least one episode or group")
    return args, inputs


def write_report(report, args):
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(report["episodes"][0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(report["episodes"])
    print(json.dumps(report["groups"], indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", action="store_true", help="Require agreement with dm_control")
    parser.add_argument("--json", type=Path, help="Summary and episode metrics")
    parser.add_argument("--csv", type=Path, help="One row per episode")
    args, inputs = parse_inputs(parser)
    write_report(evaluate(inputs, args.replay), args)


if __name__ == "__main__":
    main()
