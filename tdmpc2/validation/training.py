"""Audit runs produced by scripts/train.jl or scripts/imitate.jl using standard Python."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from walking import measure


def checkpoint(path):
    data = path.read_bytes()
    if (data[:8] != b"TDMJL001" or hashlib.sha256(data[:-32]).digest() != data[-32:]):
        raise ValueError(f"Invalid policy {path}")
    return hashlib.sha256(data).hexdigest()


def score(directory, name, task, seeds):
    rows = []
    for seed in seeds:
        ep = json.loads((directory/name/f"{seed}.json").read_text())
        if (ep["seed"] != seed or ep["task"] != task or ep["mode"] != "prior" or
                ep["steps"] != 500 or len(ep["actions"]) != 500 or
                len(ep["observations"]) != 501 or len(ep["rewards"]) != 500 or
                not math.isclose(math.fsum(ep["rewards"]), ep["score"], abs_tol=1e-9)):
            raise ValueError(f"Invalid rollout {name} {seed}")
        row = {"seed": seed, "return": ep["score"]}
        if task == "walker-walk":
            metrics = measure(ep)
            row.update({k: metrics[k] for k in ("falls", "stable_fraction", "speed_m_s", "walk_success")})
        elif task == "cartpole-balance":
            row["upright_steps"] = sum(x[1] >= .995 for x in ep["observations"][1:])
            row["final_cart_m"] = ep["observations"][-1][0]
        rows.append(row)
    return dict(mean_return=fmean(r["return"] for r in rows), rows=rows)


def audit(directory):
    history = [json.loads(line) for line in (directory/"history.jsonl").read_text().splitlines()]
    if len(history)<2 or not all(math.isfinite(r["dev"]) for r in history):
        raise ValueError("No usable learning curve")
    best = max(history, key=lambda r: r["dev"])
    result = dict(best_updates=best["updates"], best_dev=best["dev"],
                  initial_dev=history[0]["dev"], final_dev=history[-1]["dev"],
                  final_updates=history[-1]["updates"], policy_sha256=checkpoint(directory/"best.tdm"))
    if "episode" in history[0]:
        settings = json.loads((directory/"config.json").read_text())
        task = settings["task"]
        for i, row in enumerate(history):
            if (row["episode"] != i or row["decisions"] != settings["steps"]*i or
                    row["updates"] != settings["updates"]*i):
                raise ValueError("Non-contiguous training history")
            if i:
                expected = "random" if i <= settings["warmup"] else settings["mode"]
                if (row["behavior"] != expected or row["seed"] != settings["seed"]+i-1 or
                        row["seed"] in (1,2,3,4,5,401,402,403) or row["stats"]["bc"] != 0 or
                        not all(math.isfinite(x) for x in row["stats"].values())):
                    raise ValueError(f"Unexpected episode {i}")
        result.update(task=task, training="online", behavior=settings["mode"],
                      best_episode=best["episode"], decisions=history[-1]["decisions"],
                      latest_sha256=checkpoint(directory/"latest.tdm"),
                      initial=score(directory,"initial",task,range(1,6)),
                      selected=score(directory,"selected",task,range(1,6)))
    else:
        seeds = [*range(1,6), *range(501,516)]
        result.update(task="walker-walk", training="demonstration-assisted",
                      selected=score(directory,"selected","walker-walk",seeds))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {d.name: audit(d) for d in args.directories}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    for name, row in report.items():
        print(name, row["best_updates"], row["selected"]["mean_return"])
