"""Check benchmark coverage, score consistency and published error bounds."""
from pathlib import Path
import csv
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
directory = ROOT/(sys.argv[1] if len(sys.argv)>1 else "results")
tasks = {row.split()[1][:-5] for row in (ROOT/"checkpoints.sha256").read_text().splitlines()
         if row.endswith("-1.pt")}
small = {"walker-walk", "cheetah-run", "reacher-hard", "acrobot-swingup",
         "pendulum-swingup", "cartpole-swingup"}
expected = {(t, k, n) for t in tasks for k in ("mt30", "mt80", "single") for n in range(1,6)}
expected.update((t, k+"_small", 1) for t in small for k in ("mt30", "mt80"))
expected.add(("walker-walk", "mt30_full", 1))
assert len(tasks)==12 and len(expected)==193
returns = {}
with (directory/"returns.csv").open() as f:
    for row in csv.DictReader(f):
        key = (row["task"], row["controller"], int(row["seed"]))
        assert key not in returns and row["steps"]=="500"
        score = float(row["return"])
        assert 0 <= score <= 1000
        returns[key] = score
assert set(returns)==expected, set(returns)^expected
seen = set()
for mode in ("prior", "small", "full"):
    for r in json.loads((directory/f"replay_{mode}_500.json").read_text()):
        name = r["model"] if r["model"]!=r["task"] else "single"
        key = (r["task"], name if mode=="prior" else name+"_"+mode, r["seed"])
        assert key not in seen and r["steps"]==500
        assert r["mode"]==("prior" if mode=="prior" else "mppi")
        assert math.isclose(returns[key], r["score"], abs_tol=1e-9)
        assert r["observation"] < 1e-9 and r["reward"] < 1e-10 and r["total"] < 1e-8
        if mode=="prior":
            assert r["action"] < .01
        seen.add(key)
assert seen==expected
cases = json.loads((directory/"comparison.json").read_text())
assert len(cases)==36
assert {(r["model"],r["task"]) for r in cases}=={
    (k,t) for t in tasks for k in ("mt30","mt80",t)}
assert sum("action" in r for r in cases)==6
for k, limit in dict(latent=5e-6,prior=5e-4,dynamics=1e-5,reward=2e-5,q=1e-3,
                     mean=.003,action=.02).items():
    assert all(r[k] < limit for r in cases if k in r)
diffs = [returns[t,k+"_small",1]-returns[t,k,1] for t in small for k in ("mt30","mt80")]
print(len(returns), "episodes,", len(returns)*500, "decisions")
print("Small MPPI wins / ties / losses:", sum(x>0 for x in diffs),
      sum(x==0 for x in diffs), sum(x<0 for x in diffs))
