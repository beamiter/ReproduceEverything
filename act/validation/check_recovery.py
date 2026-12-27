"""Replay both disturbed trajectories with gym-aloha and verify the paired protocol.

This checks the recorded actions against independent dynamics and scoring.
It does not run inference in Python. The policy hash identifies the Julia run.
"""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from gym_aloha.env import AlohaEnv, sample_box_pose

if __package__:
    from .check_handoff import finger_ids, verify_episode
else:
    from check_handoff import finger_ids, verify_episode

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(8000, 8050)
MODES = ("once", "reobserve")
AFTER_STEP = 30


def expected_offset(seed):
    axis = seed % 2
    offset = np.zeros(2)
    coord = sample_box_pose(seed)[axis]
    offset[axis] = 0.03 if coord < (0.1, 0.5)[axis] else -0.03
    return offset


class DisturbedAloha(AlohaEnv):
    def reset(self, *, seed, options=None):
        self.offset = expected_offset(seed)
        self.steps = 0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        # The shared verifier has checked the pose, reward and finger contacts
        # of step 30 by now. Only x,y change before step 31, preserving qvel.
        if self.steps == AFTER_STEP:
            physics = self._env.physics
            xy = physics.data.qpos[16:18]
            xy += self.offset
            if not (0 <= xy[0] <= 0.2 and 0.4 <= xy[1] <= 0.6):
                raise ValueError("Displacement left the spawn rectangle")
            physics.forward()
        self.steps += 1
        return super().step(action)


def check_recovery(directory, policy_dir, *, events=None):
    rows = json.loads((directory / "evaluation.json").read_text())
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Expected every seed 8000 through 8049 exactly once, in order")
    digest = hashlib.sha256((policy_dir / "policy.zip").read_bytes()).hexdigest()
    names = [f"{m}/{s}.f32" for s in SEEDS for m in MODES]
    for r in rows:
        seed = r["seed"]
        if r["after_step"] != AFTER_STEP or r["offset"] != expected_offset(seed).tolist():
            raise ValueError(f"Wrong perturbation protocol for seed {seed}")
        if r["policy_sha"] != digest or any(r[m]["seed"] != seed for m in MODES):
            raise ValueError(f"Unmatched pair or policy for seed {seed}")

    env = DisturbedAloha(task="transfer_cube", obs_type="pixels_agent_pos")
    task = env._env.task
    # As in check_handoff.py, disable only the unused image rendering.
    task.get_observation = lambda p: {"qpos": task.get_qpos(p), "images": {"top": np.empty(0)}}
    ids = finger_ids(env._env.physics)
    checked = {mode: [] for mode in MODES}
    episodes = []
    traces = hashlib.sha256()
    changed = 0
    try:
        with ZipFile(directory / "trajectories.zip") as z:
            if sorted(z.namelist()) != sorted(names):
                raise ValueError("Archive must contain one trajectory per seed and mode")
            for row in rows:
                seed = row["seed"]
                frames = {}
                for m in MODES:
                    raw = z.read(f"{m}/{seed}.f32")
                    traces.update(raw)
                    frames[m] = np.frombuffer(raw, dtype="<f4").reshape(301, 38)
                prefix = slice(0, AFTER_STEP + 1)
                if not np.array_equal(frames["once"][prefix], frames["reobserve"][prefix]):
                    raise ValueError(f"Unequal prefix at seed {seed}")
                controls = np.s_[AFTER_STEP + 1:, 23:37]
                different = np.any(frames["once"][controls] != frames["reobserve"][controls], axis=1)
                first_change = int(np.argmax(different)) + AFTER_STEP + 1 if different.any() else None
                if first_change is not None:
                    if not row["replanned"]:
                        raise ValueError(f"Changed controls despite fallback at seed {seed}")
                    changed += 1
                pair = dict(seed=seed, offset=row["offset"], first_change=first_change,
                            replanned=row["replanned"])
                for m in MODES:
                    changes = []

                    def observe(t, score, grasp):
                        # A transition applies from this step until the next one.
                        if not changes or changes[-1][1:] != [score, grasp]:
                            changes.append([t, score, grasp])

                    checked[m].append(verify_episode(env, ids, row[m], frames[m], on_step=observe))
                    pair[m] = changes
                episodes.append(pair)
    finally:
        env.close()

    steps = sum(r["steps"] for arm in checked.values() for r in arm)
    summary = dict(pairs=len(rows), verified_steps=steps, changed_actions=changed, policy_sha256=digest)
    for mode, arm in checked.items():
        summary[mode] = dict(success=sum(r["success"] for r in arm),
                             left_hold=sum(r["left_hold"] for r in arm))
    for metric in ("success", "left_hold"):
        pairs = [(x[metric], y[metric]) for x, y in zip(checked["once"], checked["reobserve"], strict=True)]
        summary[metric] = dict(gained=pairs.count((False, True)), lost=pairs.count((True, False)))
    if events is not None:
        report = dict(schema="act-recovery/v1", steps=300, after_step=AFTER_STEP, step_seconds=0.02,
                      traces_sha256=traces.hexdigest(), summary=summary)
        with Path(events).open("x", encoding="utf-8") as out:
            # One line per seed keeps a regenerated reference easy to diff.
            out.write(json.dumps(report, allow_nan=False)[:-1] + ', "episodes": [\n')
            out.write(",\n".join(json.dumps(e, allow_nan=False) for e in episodes))
            out.write("\n]}\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "runs" / "recovery")
    parser.add_argument("policy_directory", nargs="?", type=Path, default=ROOT / "results" / "handoff")
    parser.add_argument("--events", type=Path, help="new JSON file for score and left-only contact transitions")
    args = parser.parse_args()
    print(json.dumps(check_recovery(args.directory, args.policy_directory, events=args.events), indent=2))
