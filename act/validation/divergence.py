"""Examine one Julia-vs-Python difference, with and without observation feedback."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from gym_aloha.env import AlohaEnv

from reference import batch, load, upstream


def observe(env, model, stats):
    physics = env._env.physics
    rgb = physics.render(height=480, width=640, camera_id="top")
    state = env._env.task.get_qpos(physics)
    x = batch(rgb, state, stats)
    a = model(x)[0][0] * stats["action.std"] + stats["action.mean"]
    return rgb, state, a.numpy()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["lerobot","original"], default="lerobot")
    p.add_argument("--seed", type=int, default=1064)
    args = p.parse_args()
    torch.set_num_threads(1)
    model, stats = load(args.model, upstream()["ACT"])
    r = json.loads(Path(f"runs/{args.model}/{args.seed}.json").read_text())
    tracked, free = (AlohaEnv(task="transfer_cube", obs_type="pixels_agent_pos") for _ in range(2))
    for env in (tracked,free):
        env._env.task.get_observation = lambda phys: {
            "qpos": tracked._env.task.get_qpos(phys), "images":{"top":np.empty(0)}}
        env.reset(seed=args.seed)
    targets = np.array(r["actions"],dtype=np.float32)
    report = {"seed":args.seed, "model":args.model, "chunks":[], "julia":r["summary"]}
    maxerr = 0.0
    first_mm = None
    first_reward = None
    rewards = []
    for i in range(300):
        if i % 100 == 0:
            rgb, state, actions = observe(free,model,stats)
            if i < len(targets):
                shared_rgb, shared_state, same = observe(tracked,model,stats)
                a = targets[i:i+100]
                report["chunks"].append(dict(start=i, steps=len(a),
                    changed_pixels=int((shared_rgb!=rgb).any(axis=2).sum()),
                    max_state_diff=float(np.abs(state-shared_state).max()),
                    max_closed_loop_diff=float(np.abs(a-actions[:len(a)]).max()),
                    max_shared_input_diff=float(np.abs(a-same[:len(a)]).max())))
        _, reward, done, _, _ = free.step(actions[i%100])
        rewards.append(reward)
        if i < len(targets):
            _, julia_reward, _, _, _ = tracked.step(targets[i])
            assert julia_reward == r["rewards"][i]
            q = tracked._env.physics.data.qpos
            maxerr = max(maxerr,float(np.abs(q-r["poses"][i+1]).max()))
            if first_reward is None and reward != julia_reward:
                first_reward = i+1
            if first_mm is None and np.linalg.norm(q[16:19]-free._env.physics.data.qpos[16:19]) > 0.001:
                first_mm = i+1
        if done:
            break
    report.update(first_cube_mm=first_mm, first_reward_difference=first_reward, max_replay_error=maxerr,
                  python=dict(steps=len(rewards),peak=max(rewards),success=done,total=sum(rewards)))
    print(json.dumps(report,indent=2))
    Path("runs/divergence.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
