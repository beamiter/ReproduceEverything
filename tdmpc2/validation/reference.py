"""Optional independent CPU oracle using the original TD-MPC2 implementation."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import numpy as np
from dm_control import suite
from dm_control.suite.wrappers import action_scale
import torch

ROOT = Path(__file__).resolve().parents[1]
HASH = {line.split()[1]: line.split()[0] for line in (ROOT/"checkpoints.sha256").read_text().splitlines()}
DIMS = [6]*4 + [2]*2 + [1]*6


def environment(task, seed):
    domain, name = task.split("-", 1)
    return action_scale.Wrapper(suite.load(domain, name.replace("-", "_"),
                                           task_kwargs={"random": seed}), minimum=-1, maximum=1)


def observation(step):
    return np.concatenate([v.flatten() for v in step.observation.values()])


def build(n):
    from tdmpc2 import TDMPC2
    from common.world_model import WorldModel
    from common.layers import api_model_conversion

    multi = n in (30, 80)
    filename = f"mt{n}-1M.pt" if multi else f"{n}-1.pt"
    path = ROOT / "assets" / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH[filename]:
        raise ValueError("Unexpected weights")
    raw = torch.load(path, map_location="cpu", weights_only=False)
    width = 24 if n == 30 else 39
    # Three early cartpole checkpoints use flat Sequential layer names.
    # Rename only their dense and LN keys. Preserve all data and the Q stacks.
    if "_encoder.state.1.weight" in raw["model"] and "_encoder.state.0.weight" not in raw["model"]:
        for head, layers in {"_encoder.state": ("1","2","4","5"),
                             "_dynamics": ("0.0","0.1","0.3","0.4","0.6","1"),
                             "_reward": ("0","1","3","4","6"),
                             "_pi": ("0","1","3","4","6")}.items():
            remapped = {}
            for old, new in zip(layers, ("0","0.ln","1","1.ln","2","2.ln")):
                for part in ("weight", "bias"):
                    remapped[f"{head}.{new}.{part}"] = raw["model"].pop(f"{head}.{old}.{part}")
            raw["model"].update(remapped)
    meta = raw["metadata"]
    d = 6
    if not multi:
        width = raw["model"]["_encoder.state.0.weight"].shape[-1]
        d = raw["model"]["_pi.2.bias"].shape[0]//2
        meta.update(task_dim=0, tasks=[n])
    cfg = SimpleNamespace(**meta, obs="state", obs_shape={"state": (width,)},
                          action_dim=d, action_dims=DIMS+[6]*(n-len(DIMS)) if multi else [d],
                          multitask=multi, episodic=False, log_std_min=-10., log_std_max=2.,
                          num_samples=512, num_elites=64, num_pi_trajs=24,
                          iterations=6, horizon=3, temperature=.5, min_std=.05, max_std=2.)
    model = WorldModel(cfg).eval()
    model.load_state_dict(api_model_conversion(model.state_dict(), raw["model"]))
    # The upstream constructor hardcodes CUDA and creates optimizers. Use its
    # inference methods unchanged with an explicitly assembled CPU instance.
    agent = TDMPC2.__new__(TDMPC2)
    torch.nn.Module.__init__(agent)
    agent.cfg, agent.model = cfg, model
    agent.device = torch.device("cpu")
    agent.discount = torch.full((n,), .99) if multi else .99
    agent._prev_mean = torch.zeros(cfg.horizon, d)
    return agent


def planner_case(agent, obs, task, prefix, archive):
    from common import math
    cfg = agent.cfg
    policy, candidates, terminal, gumbel = [], [], [], []
    normal, normal_like, topk = torch.randn, torch.randn_like, torch.topk
    indices, values = [], []

    def rank(x, *args, **kwargs):
        result = topk(x, *args, **kwargs)
        indices.append((result.indices+1).tolist())
        values.append(x.tolist())
        return result
    d = DIMS[task.item()]

    def like(*args, **kwargs):
        sample = normal_like(*args, **kwargs)
        (policy if len(sample) == cfg.num_pi_trajs else terminal).append(sample[:, :d])
        return sample

    def gaussian(*args, **kwargs):
        sample = normal(*args, **kwargs)
        candidates.append(sample[:, :, :d])
        return sample

    def select(p):
        sample = -torch.empty_like(p).exponential_().log()
        gumbel.append(sample)
        return (p.log() + sample).softmax(0).argmax(-1)

    torch.manual_seed(42)
    agent._prev_mean.zero_()
    agent._prev_mean[:, :d] = torch.rand(cfg.horizon, d)*2-1
    init = agent._prev_mean[:, :d].flatten().tolist()
    with patch.object(torch, "topk", rank), patch.object(torch, "randn_like", like), patch.object(torch, "randn", gaussian), \
         patch.object(math, "gumbel_softmax_sample", select):
        a = agent._plan(obs, t0=False, eval_mode=True, task=task)
    for key, data in dict(policy=policy, candidates=candidates, terminal=terminal, gumbel=gumbel).items():
        archive.writestr(prefix+"/"+key, torch.stack(data).numpy().astype("<f4").tobytes())
    return dict(initial=init, indices=indices, values=values, action=a[:d].tolist(), mean=agent._prev_mean[:, :d].flatten().tolist())


@torch.no_grad()
def generate(archive):
    from common import math
    cases = []
    for n in (30, 80):
        agent = build(n)
        cfg, model = agent.cfg, agent.model
        for i, d in enumerate(DIMS):
            name = cfg.tasks[i]
            env = environment(name, 1)
            initial = observation(env.reset())
            obs = torch.zeros(1, cfg.obs_shape["state"][0])
            obs[0, :len(initial)] = torch.from_numpy(initial)
            task = torch.tensor([i])
            z = model.encode(obs, task)
            a = model.pi(z, task)[1]["mean"]
            q = math.two_hot_inv(model.Q(z, a, task, return_type="all"), cfg)
            r = math.two_hot_inv(model.reward(z, a, task), cfg)
            case = dict(model=f"mt{n}", task=name, observation=initial.tolist(),
                        latent=z.flatten().tolist(), prior=a[0, :d].tolist(),
                        next=model.next(z, a, task).flatten().tolist(),
                        q=q.flatten().tolist(), reward=r.item())
            if i in [1, 5, 10]:
                key = f"mt{n}/{name}"
                case["plan"] = planner_case(agent, obs, task, key, archive)
            env.close()
            cases.append(case)
    if "--single" in sys.argv:
        for x in cases[:12]:
            agent = build(x["task"])
            model, cfg = agent.model, agent.cfg
            obs = torch.tensor(x["observation"], dtype=torch.float32).reshape(1,-1)
            z = model.encode(obs, None)
            a = model.pi(z, None)[1]["mean"]
            q = math.two_hot_inv(model.Q(z, a, None, return_type="all"), cfg)
            r = math.two_hot_inv(model.reward(z, a, None), cfg)
            cases.append(dict(model=x["task"], task=x["task"], observation=x["observation"],
                              latent=z.flatten().tolist(), prior=a.flatten().tolist(),
                              next=model.next(z, a, None).flatten().tolist(),
                              q=q.flatten().tolist(), reward=r.item()))
    archive.writestr("cases.json", json.dumps(cases))
    if "--single" in sys.argv:
        for case in cases:
            case.pop("plan", None)
            for key in ("latent", "next"):
                case[key] = [round(value, 7) for value in case[key]]
        (ROOT/"runs/reference.json").write_text(json.dumps(cases, separators=(",", ":")))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()/"tdmpc2"))
    torch.set_num_threads(1)
    (ROOT/"runs").mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT/"runs/reference.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        generate(zf)
