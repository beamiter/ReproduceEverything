"""Replay Float32 learner targets with the unmodified gym-aloha dynamics and reward."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from gym_aloha.env import AlohaEnv
import numpy as np


def finger_ids(physics):
    geom = lambda name: physics.model.name2id(name, "geom")
    left = {geom(f"vx300s_left/10_{side}_gripper_finger") for side in ("left", "right")}
    right = {geom(f"vx300s_right/10_{side}_gripper_finger") for side in ("left", "right")}
    return geom("red_box"), left, right | {geom("table")}


def left_only(physics, ids):
    if physics.data.qpos[18] <= 0.1:
        return False
    cube, required, excluded = ids
    pairs = physics.data.contact.geom[:physics.data.ncon]
    touched = set(pairs[pairs[:, 0] == cube, 1])
    touched.update(pairs[pairs[:, 1] == cube, 0])
    return required <= touched and touched.isdisjoint(excluded)


def verify_episode(env, ids, record, frames, *, on_step=None):
    seed = record["seed"]
    physics = env._env.physics
    if frames.shape != (301, 38) or not np.isfinite(frames).all() or np.any(frames[0, 23:]):
        raise ValueError(f"Invalid trajectory at seed {seed}")
    env.reset(seed=seed)
    np.testing.assert_array_equal(physics.data.qpos.astype(np.float32), frames[0, :23])
    rewards = []
    first = held = 0
    # AlohaEnv marks done at the first score of 4. Its dm_control environment
    # continues, so do not reset or apply any substitute controls after success.
    for t, frame in enumerate(frames[1:], start=1):
        _, reward, done, _, _ = env.step(frame[23:37])
        if reward != frame[37] or bool(done) != (reward == 4):
            raise ValueError(f"Reward mismatch at seed {seed}, step {t}")
        if not np.array_equal(physics.data.qpos.astype(np.float32), frame[:23]):
            raise ValueError(f"Pose mismatch at seed {seed}, step {t}")
        rewards.append(reward)
        if done and not first:
            first = t
        grasp = left_only(physics, ids)
        held = held + 1 if grasp else 0
        if on_step is not None:
            on_step(t, int(reward), bool(grasp))
    expected = dict(steps=len(rewards), peak=max(rewards), total=sum(rewards), success=bool(first),
                    first_success=first, left_hold=held >= 10, hold_steps=held)
    for key, value in expected.items():
        if record[key] != value:
            raise ValueError(f"Seed {seed} {key}: archive {record[key]}, replay {value}")
    return expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results" / "handoff")
    parser.add_argument("--model", choices=("scratch","full","query"), default="scratch")
    args = parser.parse_args()
    directory = args.directory
    records = json.loads((directory / "evaluation.json").read_text())
    names = [f"{args.model}/{r['seed']}.f32" for r in records]
    if not records or len(set(names)) != len(records):
        raise ValueError("Empty or duplicate episode list")
    env = AlohaEnv(task="transfer_cube", obs_type="pixels_agent_pos")
    # Skip rendering unused observations. Use gym-aloha for control and scoring.
    task = env._env.task
    task.get_observation = lambda p: {"qpos": task.get_qpos(p), "images": {"top": np.empty(0)}}
    ids = finger_ids(env._env.physics)
    try:
        checked = []
        with ZipFile(directory / "trajectories.zip") as z:
            if sorted(z.namelist()) != sorted(names):
                raise ValueError("Archive entries differ from recorded episodes")
            for name, record in zip(names, records, strict=True):
                frames = np.frombuffer(z.read(name), dtype="<f4").reshape(-1, 38)
                checked.append(verify_episode(env, ids, record, frames))
    finally:
        env.close()
    print(json.dumps(dict(episodes=len(checked), verified_steps=sum(r["steps"] for r in checked),
                          successes=sum(r["success"] for r in checked),
                          left_holds=sum(r["left_hold"] for r in checked))))


if __name__ == "__main__":
    main()
