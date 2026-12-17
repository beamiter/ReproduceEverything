"""Audit a directory of small G1 runs, without loading any serialized policies."""

import argparse
import hashlib
import json
import math
from pathlib import Path

TRACKERS = ("instanttrack", "blinkmimic", "xmimic", "nablamimic")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(data):
    if isinstance(data, list):
        return all(map(finite, data))
    if isinstance(data, dict):
        return all(map(finite, data.values()))
    return not isinstance(data, float) or math.isfinite(data)


def audit(root, name):
    directory = root / name
    report = directory / "report.json"
    checkpoint = directory / "policy.jls"
    r = json.loads(report.read_text())
    require(finite(r), f"{name} non-finite metric")
    require((r["smoke"] or r.get("pilot")) and r["reload_matches"] and checkpoint.stat().st_size > 0,
            f"{name} missing reload check or policy")
    rows = r["history"]
    n = len(rows)
    require(n >= 3, f"{name} needs at least three iterations")
    require(len(r["prefix"]) == len(r["evaluations"]) == len(r["before"]) > 0, "missing evaluations")
    for trial in r["before"] + r["prefix"] + r["evaluations"]:
        require(0 < trial["steps"] <= trial["requested"], "invalid length")
        require(trial["failed"] or trial["steps"] == trial["requested"], "silent truncation")
    for trial in r["prefix"]:
        require(not trial["failed"] and trial["steps"] == (50 if name == "xsoma" else 25),
                f"{name} failed short evaluation")
    result = dict(size="smoke" if r["smoke"] else "pilot",
                  iterations=n, updates=r["updates"], world_updates=r["world_updates"],
                  reload_matches=True, report_sha256=sha(report), checkpoint_sha256=sha(checkpoint),
                  before=r["before"], prefix=r["prefix"], evaluations=r["evaluations"])
    if name == "xsoma":
        require(r["tiles"] > 0 and r["horizon"] == 48 and r["updates"] == 2*n and
                r["world_updates"] == n, "wrong XSoma setup")
        require(len(r["evaluations"]) == 3, "missing velocity commands")
        for row in rows:
            info = row["info"]
            require(info["noisy"] == info["deterministic"] > 0, "incorrect exploration split")
            require(len(row["update"]["metrics"]) == 2 and
                    all(g["actor_grad_norm"] > 0 for g in row["update"]["metrics"]), "invalid gradient")
        result.update(horizon=r["horizon"], tiles=r["tiles"])
    else:
        require(r["updates"] == n and r["name"] == name and r["fps"] == 60, "wrong tracking setup")
        require(all(row["collection"]["transitions"] > 0 for row in rows), "no transitions")
        if name == "nablamimic":
            require(r["world_updates"] == 0, "unexpected model training")
            for row in rows:
                require(row["gradient_rms"] > 0 and math.isclose(row["target_rms"], 0.02, abs_tol=1e-6)
                        and len(row["losses"]) == 4, "invalid gradient regression")
            result.update(last_losses=rows[-1]["losses"], target_rms=rows[-1]["target_rms"])
        else:
            require(r["world_updates"] == (n if r["smoke"] else 3*n) and
                    all(row["update"]["actor_grad_norm"] > 0 for row in rows),
                    "invalid tracking update")
            parallel = sum(row["parallel"] for row in rows)
            require(parallel == (n if name == "xmimic" else 0), "unexpected scheduling")
            if name == "xmimic":
                require(r["threads"] >= 3, "parallel test requires at least three threads")
            probes = [row["probe"] for row in rows if row["probe"]]
            rates = [row["update"]["actor_rate"] for row in rows]
            if name == "instanttrack":
                require(not probes and len(set(rates)) == 1, "unexpected curriculum")
            else:
                require(probes and 0 < r["decay_at"] <= (1 if r["smoke"] else 200)
                        and rates[0] > rates[-1] and rates == sorted(rates, reverse=True), "missing curriculum")
            result.update(parallel_iterations=parallel, rate_start=rates[0], rate_end=rates[-1],
                          decay_at=r["decay_at"], probe_sweeps=len(probes),
                          probe_failures=sum(p["failures"] for p in probes))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("xml", type=Path)
    p.add_argument("motion", type=Path)
    p.add_argument("--tracking-only", action="store_true", help="only check the three world-model trackers")
    args = p.parse_args()
    names = TRACKERS[:3] if args.tracking_only else (*TRACKERS, "xsoma")
    runs = {name: audit(args.root, name) for name in names}
    print(json.dumps(dict(xml_sha256=sha(args.xml), motion_sha256=sha(args.motion), runs=runs),
                     allow_nan=False, indent=2))
