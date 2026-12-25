"""Check 30-iteration G1 NablaMimic stability on both.npz for one engine.

ROOT contains legacy/nablamimic and seedN/nablamimic (at least seed1 and
seed2). Use identical settings except for the actor objective and seed.
The scores come from the validation log at iterations 0 and 30. Checkpoint
hashes distinguish initial, selected and final files without deserialization.
Replaying their contents requires the simulator and the original assets.
"""

import argparse
from decimal import Decimal
import json
import math
from pathlib import Path
import re

from verify_mimic_runs import audit, audit_trial, number, require, sha

ITERATIONS = 30
MIN_RETURN = 0.98


def read_run(directory, seed, objective):
    folder = directory / "nablamimic"
    for name in ("initial.jls", "policy.jls", "best.jls", "report.json"):
        file = folder / name
        require(file.is_file() and file.stat().st_size > 0, f"{directory.name} missing or empty {name}")
    checked = audit(directory, "nablamimic", require_balance=True)
    report = json.loads((folder / "report.json").read_text())
    require(checked["iterations"] == ITERATIONS and report["reload_matches"] is True,
            "expected 30 updates and a verified final checkpoint")
    cfg = report.get("nabla_update")
    require(cfg and cfg["objective"] == objective and cfg["seed"] == seed,
            f"expected {objective} with seed {seed}")
    selection = report.get("selection")
    require(selection and selection["source"] == "validation" and selection["clips"] == ["both.npz"],
            "expected both.npz as the sole validation clip")
    # audit() checks the exact schedule, denominators, means and ranking.
    # Always take the final candidate, even when an earlier one won.
    candidates = selection["candidates"]
    initial, final = (c["evaluations"][0] for c in (candidates[0], candidates[-1]))
    for candidate in candidates:
        row = candidate["evaluations"][0]
        require(row["normalized_return"] <= row["steps"] / row["requested"] + 1e-5,
                "validation return exceeds the maximum for the executed steps")
    for key in ("before", "prefix", "evaluations"):
        for i, row in enumerate(report[key], 1):
            audit_trial(row, i)
    lengths = [r["requested"] for r in report["before"]]
    require(lengths == [r["requested"] for r in report["evaluations"]], "training horizons changed")

    first_hash = sha(folder / "initial.jls")
    last_hash = checked["checkpoint_sha256"]
    best_hash = checked["selection"]["checkpoint_sha256"]
    winner = selection["best_iteration"]
    require(first_hash != last_hash, "final policy duplicates initialization")
    require((best_hash == first_hash) == (winner == 0),
            "best and initial checkpoints disagree with selection")
    require((best_hash == last_hash) == (winner == ITERATIONS),
            "best and final checkpoints disagree with selection")
    if objective == "window":
        require(not final["failed"] and final["steps"] == final["requested"] and
                final["normalized_return"] >= MIN_RETURN,
                f"seed{seed} failed final full-clip validation or scored below {MIN_RETURN}")

    settings = dict(engine=checked.get("engine", "mujoco"), solver=checked.get("solver"),
                    size=checked["size"], fps=report["fps"], threads=report.get("threads"),
                    balance_clips=report.get("balance_clips", False),
                    training_steps=lengths, validation_steps=final["requested"], every=selection["every"],
                    update={k: v for k, v in cfg.items() if k not in ("objective", "seed")})
    if "curriculum" in report:
        settings["curriculum"] = {k: v for k, v in report["curriculum"].items() if k != "history"}
    result = dict(seed=seed, objective=objective, initial_return=initial["normalized_return"],
                  final_return=final["normalized_return"], final_steps=final["steps"],
                  final_failed=final["failed"], change=final["normalized_return"] - initial["normalized_return"],
                  best_iteration=winner, initial_sha256=first_hash, policy_sha256=last_hash,
                  best_sha256=best_hash, report_sha256=checked["report_sha256"])
    return settings, (report["before"], initial), result


def summarize(root, min_gain=0.05):
    require(number(min_gain) and min_gain >= 0, "minimum gain must be finite and nonnegative")
    seeds = {}
    for path in root.iterdir():
        match = re.fullmatch(r"seed([0-9]+)", path.name)
        if match and path.is_dir():
            seed = int(match[1])
            require(path.name == f"seed{seed}", "ambiguous seed directory")
            seeds[seed] = path
    require(1 in seeds and 2 in seeds, "expected seed1 and seed2 directories")
    settings, initial, legacy = read_run(root / "legacy", 1, "bootstrap")
    runs = {}
    for seed in sorted(seeds):
        config, before, run = read_run(seeds[seed], seed, "window")
        require(config == settings, f"seed{seed} setup differs from legacy")
        if seed == 1:
            require(run["initial_sha256"] == legacy["initial_sha256"] and before == initial,
                    "seed1 and legacy must start from the same policy and evaluations")
        runs[seed] = run
    for key in ("initial_sha256", "policy_sha256"):
        require(len({r[key] for r in runs.values()}) == len(runs), f"seeds share the same {key}")
    require(all(r["policy_sha256"] != legacy["policy_sha256"] for r in runs.values()),
            "window run reuses the legacy final policy")
    # Compare the logged decimal scores strictly. Binary subtraction can
    # otherwise turn an exact gain of 0.05 into 0.050000000000000044.
    gain = Decimal(str(runs[1]["final_return"])) - Decimal(str(legacy["final_return"]))
    require(gain > Decimal(str(min_gain)), f"seed1 final gain must exceed {min_gain}")
    means = {key: math.fsum(r[key] for r in runs.values()) / len(runs)
             for key in ("initial_return", "final_return", "change")}
    return dict(iterations=ITERATIONS, validation="both.npz", settings=settings, legacy=legacy,
                seeds=list(runs.values()), window_mean=means, seed1_gain=float(gain),
                min_return=MIN_RETURN, min_gain_exclusive=min_gain)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--min-gain", type=float, default=0.05,
                        help="seed1 must beat legacy by more than this amount at iteration 30")
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.root, args.min_gain), allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
