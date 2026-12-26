"""Reference only. Set PYTHONPATH to the pinned real-stanford/diffusion_policy checkout."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import dill
import numpy as np
import torch
from diffusers import DDPMScheduler
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
from diffusion_policy.model.diffusion.transformer_for_diffusion import TransformerForDiffusion
from diffusion_policy.policy.diffusion_transformer_lowdim_policy import DiffusionTransformerLowdimPolicy

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "fa302d345467ef5927d60f3fd7cdd222e1ee8fda52216ca64323a08e2ce700a8"


def load_policy():
    path = ROOT / "assets/transformer.ckpt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("unexpected checkpoint")
    checkpoint = torch.load(path, map_location="cpu", pickle_module=dill, weights_only=False)
    model = TransformerForDiffusion(input_dim=2, output_dim=2, horizon=10, n_obs_steps=2,
                                    cond_dim=20, n_layer=8, n_head=4, n_emb=256,
                                    causal_attn=True, time_as_cond=True, obs_as_cond=True)
    schedule = DDPMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2",
                             variance_type="fixed_small", clip_sample=True, prediction_type="epsilon")
    policy = DiffusionTransformerLowdimPolicy(model=model, noise_scheduler=schedule,
                                              horizon=10, obs_dim=20, action_dim=2,
                                              n_action_steps=8, n_obs_steps=2, obs_as_cond=True)
    policy.load_state_dict(checkpoint["state_dicts"]["ema_model"], strict=True)
    return policy.eval()


def start(params, seed):
    env = PushTKeypointsEnv(legacy=True, agent_keypoints=False, keypoint_visible_rate=1.0, **params)
    env.seed(seed)
    obs = env.reset()[:20].astype(np.float32)
    return dict(env=env, seed=seed, history=np.stack([obs, obs]),
                noise=np.random.RandomState(seed + 1_000_000), steps=0, score=0., success=False)


def predict(policy, tasks):
    obs = torch.from_numpy(np.stack([t["history"] for t in tasks]))
    # Only replace the noise source, so both runtimes start from identical draws.
    draws = iter(np.stack([t["noise"].randn(100, 10, 2) for t in tasks], axis=1).astype(np.float32))

    def randn(size, **kw):
        sample = torch.from_numpy(next(draws))
        assert sample.shape == size
        return sample

    with patch("torch.randn", randn):
        result = policy.predict_action({"obs": obs})
    assert next(draws, None) is None
    return result["action"].numpy()


def advance(task, action):
    obs, reward, done, info = task["env"].step(action)
    task["history"][0] = task["history"][1]
    task["history"][1] = obs[:20]
    task["steps"] += 1
    task["score"] = max(task["score"], float(reward))
    task["success"] = bool(done)
    return dict(pose=list(info["pos_agent"]) + list(info["block_pose"]), reward=float(reward))


def fixture(policy, params):
    task = start(params, 100000)
    result = dict(keypoints=params["local_keypoint_map"]["block"].tolist(), plans=[])
    for _ in range(4):
        history = task["history"].copy()
        sample = torch.linspace(-1., 1., 20).reshape(1, 10, 2)
        cond = policy.normalizer["obs"].normalize(torch.from_numpy(history[None]))
        epsilon = [policy.model(sample, t, cond)[0].tolist() for t in (99, 50, 0)]
        actions = predict(policy, [task])[0]
        states = [advance(task, a) for a in actions]
        result["plans"].append(dict(obs=history.tolist(), epsilon=epsilon,
                                    actions=actions.tolist(), states=states))
    return result


def evaluate(policy, params, count, start_seed):
    tasks = [start(params, start_seed + i) for i in range(count)]
    while active := [t for t in tasks if t["steps"] < 300 and not t["success"]]:
        for task, actions in zip(active, predict(policy, active)):
            for action in actions:
                advance(task, action)
                if task["steps"] >= 300 or task["success"]:
                    break
        print("active", len(active), "steps", max(t["steps"] for t in tasks), flush=True)
    return [{k: t[k] for k in ("seed", "steps", "score", "success")} for t in tasks]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--start-seed", type=int, default=100000)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with torch.inference_mode():
        policy = load_policy()
        params = PushTKeypointsEnv.genenerate_keypoint_manager_params()
        fixtures = fixture(policy, params)
        (args.output / "reference.json").write_text(json.dumps(fixtures, allow_nan=False) + "\n")
        if args.count:
            runs = evaluate(policy, params, args.count, args.start_seed)
            (args.output / "python.json").write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")
            print("mean", np.mean([t["score"] for t in runs]), "success", sum(t["success"] for t in runs))
