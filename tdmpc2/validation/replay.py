"""Re-run saved Julia actions in dm_control and check policy on the saved states."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from reference import ROOT, build, environment, observation


@torch.no_grad()
def replay(path, agent):
    ep = json.loads(path.read_text())
    name = ep["task"]
    env = environment(name, ep["seed"])
    observations = [observation(env.reset())]
    rewards = []
    for a in ep["actions"]:
        control = np.array(a, dtype=np.float64)
        r = env.step(control).reward
        step = env.step(control)
        rewards.append(r + step.reward)
        observations.append(observation(step))
    assert step.last() == (ep["steps"] == 500)
    env.close()
    obs = np.asarray(ep["observations"])
    assert len(rewards) == ep["steps"] == len(ep["rewards"])
    assert len(obs) == len(rewards)+1
    result = {k: ep[k] for k in ("model", "mode", "task", "seed", "steps", "score")}
    result.update(observation=float(np.max(np.abs(observations-obs))),
                  reward=float(np.max(np.abs(np.asarray(rewards)-ep["rewards"]))),
                  total=abs(float(sum(rewards))-ep["score"]))
    if ep["mode"] == "prior":
        i = list(agent.cfg.tasks).index(name)
        x = torch.zeros(len(rewards), agent.cfg.obs_shape["state"][0])
        x[:, :obs.shape[1]] = torch.as_tensor(obs[:-1])
        task = torch.tensor([i]) if agent.cfg.multitask else None
        z = agent.model.encode(x, task)
        mean = agent.model.pi(z, task)[1]["mean"][:, :len(ep["actions"][0])]
        diff = np.abs(mean.numpy()-ep["actions"])
        result.update(action=float(diff.max()), action_mae=float(diff.mean()))
    return result


def main():
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()/"tdmpc2"))
    torch.set_num_threads(1)
    agents = {f"mt{n}": build(n) for n in (30, 80)}
    for folder in sys.argv[2:] or ["prior_500", "small_500", "full_500"]:
        directory = ROOT/"runs"/folder
        rows = []
        for path in sorted(directory.glob("*.json")):
            key = path.name.split("-")[0]
            if key == "single":
                key = path.stem.split("-",1)[1].rsplit("-",1)[0]
                if key not in agents:
                    agents[key] = build(key)
            row = replay(path, agents[key])
            rows.append(row)
            if row["observation"] > 1e-10 or row["reward"] > 1e-10:
                print(path.name, row, flush=True)
        assert rows
        print(folder, len(rows), {k: max(row.get(k, 0) for row in rows)
                                 for k in ("observation", "reward", "total", "action")})
        (ROOT/"runs"/f"replay_{folder}.json").write_text(json.dumps(rows, indent=2))
        assert all(r["observation"] < 1e-9 and r["reward"] < 1e-10 and
                   r["total"] < 1e-8 and r.get("action", 0) < 1e-2 for r in rows)


if __name__ == "__main__":
    main()
