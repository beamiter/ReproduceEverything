r"""Check paired, observation-only walker trials from two scratch checkpoints.

    python validation/scratch.py runs/scratch-primary results/scratch/initial.walk \
        results/scratch/trained.walk --replay --json runs/scratch-primary/audit.json \
        --csv runs/scratch-primary/audit.csv

Read DIR/{initial,trained}/SEED.json. Require the complete requested seed
set and matching resets. The checks on hashes and policy budgets verify the
recorded declarations. The Julia action test separately checks the policy
outputs. --replay checks the recorded transitions and original environment
rewards in dm_control and samples floor contacts every 25 ms after warm-up.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import walking as walk
else:
    import walking as walk

PRIMARY = (*range(1, 6), *range(501, 516))
FRESH = tuple(range(601, 701))
SPLITS = {"primary": PRIMARY, "fresh": FRESH, "both": PRIMARY + FRESH}
BUDGET = dict(policy_calls=walk.STEPS, env_steps=walk.STEPS,
              preview_steps=0, official_weights=False)


def check_trace(ep, seed, group, digest):
    if ep.get("seed") != seed or ep.get("model") != group or ep.get("mode") != "scratch":
        raise ValueError(f"Expected scratch {group} for seed {seed}")
    config = ep.get("config")
    if not isinstance(config, dict) or config.get("policy_sha256") != digest:
        raise ValueError(f"Checkpoint mismatch for {group} seed {seed}")
    for key, value in BUDGET.items():
        if type(config.get(key)) is not type(value) or config[key] != value:
            raise ValueError(f"Expected {key}={value} for {group} seed {seed}")


def paired_episodes(directory, digests, seeds):
    expected = {f"{s}.json" for s in seeds}
    for group in digests:
        found = {p.name for p in (directory/group).glob("*.json")}
        if found != expected:
            raise ValueError(f"Holdout mismatch for {group}, missing {sorted(expected-found)}, "
                             f"unexpected {sorted(found-expected)}")
    for seed in seeds:
        reset = None
        for group, digest in digests.items():
            path = directory/group/f"{seed}.json"
            ep = json.loads(path.read_text())
            check_trace(ep, seed, group, digest)
            start = ep["observations"][:1], ep["poses"][:1]
            if reset is not None and start != reset:
                raise ValueError(f"Different initial observation or pose for seed {seed}")
            reset = start
            yield group, path, ep


def audit(directory, initial, trained, split="primary", replay=False):
    digests = {name: sha256(p.read_bytes()).hexdigest()
               for name, p in (("initial", initial), ("trained", trained))}
    if len(set(digests.values())) != 2:
        raise ValueError("Expected distinct initial and trained checkpoint files")
    pairs = paired_episodes(directory, digests, SPLITS[split])
    report = walk.evaluate_episodes(pairs, replay, contacts=replay)
    report.update(split=split, policy_sha256=digests, declared_budget_per_episode=BUDGET)
    if replay:
        report["settings"]["contact_sample_s"] = walk.DT/2
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("initial", type=Path, help="Random checkpoint file")
    parser.add_argument("trained", type=Path, help="Selected checkpoint file")
    parser.add_argument("--split", choices=SPLITS, default="primary",
                        help="primary = 1..5 and 501..515, fresh = 601..700, both = union")
    parser.add_argument("--replay", action="store_true", help="Require agreement with dm_control")
    parser.add_argument("--json", type=Path, help="Summary and episode metrics")
    parser.add_argument("--csv", type=Path, help="One row per episode")
    args = parser.parse_args()
    report = audit(args.directory, args.initial, args.trained, args.split, args.replay)
    walk.write_report(report, args)


if __name__ == "__main__":
    main()
