"""Cross-check the interpolation rule on the five published paper curves."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from report import check, validate_curve
from sources import RELEASES
from study import describe, nabla_crossings

# Update ranges from docs/results/lafan1_v2/README.md at the pinned release.
RANGES = {"0.866": [1151, 1414], "0.875": [1705, 1986], "0.882": [2197, 2872],
          "0.9": [5188, 5931], "0.92": [10452, 12593]}


def compare(data):
    check(data["columns"] == ["update", "hours", "full_norm_return", "failed_clips"], "Wrong reference format")
    trials = []
    for seed, rows in data["curves"]["nominal_origin"]["seeds"].items():
        curve = [dict(iteration=i, seconds=hours * 3600, score=v, failures=f) for i, hours, v, f in rows]
        validate_curve(curve)
        check(curve[-1]["iteration"] == 24000, "Incomplete paper curve")
        trials.append(dict(seed=int(seed), curve=curve))
    check(len(trials) == 5, "Wrong reference cohort")
    levels = nabla_crossings(trials)
    for k, expected in RANGES.items():
        item = levels[k]
        check(not item["misses"] and [round(item["updates"][x]) for x in ("min", "max")] == expected,
              "Wrong interpolated range at " + k)
    return dict(seeds=len(trials), last_score=describe(t["curve"][-1]["score"] for t in trials),
                interpolated={k: levels[k] for k in RANGES})


def main(reference, out):
    pin = RELEASES["nablamimic"]
    prefix = f"https://raw.githubusercontent.com/{pin['repo']}/{pin['commit']}/docs/results/"
    url = prefix + "reference/nablamimic_arxiv_v2_lafan1.json"
    payload = reference.read_bytes()
    digest = sha256(payload).hexdigest()
    check(digest == "0294a8a6acd86a6909b162e7f87b8149417324dbfa2575a5197f3708807ca5d1", "Changed reference file")
    result = dict(reference=url, sha256=digest, table=prefix + "lafan1_v2/README.md",
                  **compare(json.loads(payload)))
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Pinned nablamimic_arxiv_v2_lafan1.json")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.reference, args.out)
