#!/usr/bin/env python3
"""Compare every saved Julia step against MimicNow's PyTorch Policy, FK and MDP.

Use deterministic episodes with a fresh observation history. Tests action predictions and
post-step metrics on the recorded states, without rerunning a physics backend.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from convert_actor import load_upstream

LIMITS = dict(action=2e-5, reward=2e-6, body_rmse_m=2e-6, margin=2e-6)


def unpack(rows):
    return (rows[:, :3], rows[:, 3:12].reshape(-1, 3, 3), rows[:, 12:15],
            rows[:, 15:18], rows[:, 18:47], rows[:, 47:76])


@torch.no_grad()
def compare(path, policy, kin, MotionLib, MDP, default_q):
    with np.load(path, allow_pickle=False) as replay:
        data = {name: torch.from_numpy(array) for name, array in replay.items()}
    n = len(data["actions"])
    if n < 1:
        raise ValueError(f"empty replay {path}")
    for key, shape in (("actions", (n, 29)), ("rewards", (n,)), ("errors", (n,)), ("margins", (n,)),
                       ("states", (n+1, 76)), ("reference", (n+1, 76))):
        if data[key].shape != shape or not torch.isfinite(data[key]).all():
            raise ValueError(f"invalid {key} in {path}")
    # Keep the saved Julia metrics in their original precision when differencing.
    refs = data["reference"].float()
    states = data["states"].float()
    if "lookahead" in data:
        extra = data["lookahead"]
        if extra.shape != (len(extra), 76) or len(extra) > 9 or not torch.isfinite(extra).all():
            raise ValueError(f"invalid lookahead in {path}")
        refs = torch.cat((refs, extra.float()))
    # The GPU-resident store constructor is unnecessary for a single CPU clip.
    motion = MotionLib.__new__(MotionLib)
    motion.kin = kin
    motion.root_p, motion.root_R, motion.root_v, motion.root_w, motion.q, motion.qd = unpack(refs)
    motion.clip_id = torch.zeros(len(refs), dtype=torch.long)
    motion.clip_end = torch.tensor([len(refs) - 1])
    mdp = MDP(kin, motion, default_q)
    actions = data["actions"].float()
    initial = data.get("initial_action", torch.zeros(29)).float()
    if initial.shape != (29,) or not torch.isfinite(initial).all():
        raise ValueError(f"invalid initial_action in {path}")
    prev = torch.cat((initial[None], actions[:-1]))
    steps = torch.arange(n)
    obs = mdp.obs(unpack(states[:-1]), prev, torch.zeros(n, 33), steps)
    output = []
    for f in steps.split(256):
        hist = obs[(f[:, None] + torch.arange(-9, 1)).clamp_min(0)]
        output.append(policy(hist, motion.goal(f, 10)))

    future = unpack(states[1:])
    reward, terms = mdp.reward(future, steps + 1, actions, prev, terms=True)
    height = (motion.root_p[steps+1, 2] - future[0][:, 2]).abs() / mdp.cfg.term_height
    tilt = (motion.root_R[steps+1, 2, 2] - future[1][:, 2, 2]).abs() / mdp.cfg.term_tilt
    margin = torch.maximum(height, tilt)
    failed = mdp.termination(future, steps+1)
    if not torch.equal(failed, data["margins"] > 1) or failed[:-1].any():
        raise AssertionError(f"termination mask mismatch in {path}")
    diffs = dict(action=torch.cat(output) - actions, reward=reward - data["rewards"],
                 body_rmse_m=terms["e_body_pos"].sqrt() - data["errors"], margin=margin - data["margins"])
    errors = {key: diff.abs().max().item() for key, diff in diffs.items()}
    for key, value in errors.items():
        if not value <= LIMITS[key]:
            raise AssertionError(f"{path}: max {key} error {value:.8g} exceeds {LIMITS[key]}")
    return dict(replay=path.name, steps=n, failed=bool(failed[-1]), max_abs_error=errors)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("replays", type=Path, nargs="+")
    parser.add_argument("--upstream", type=Path, required=True, help="trusted upstream checkout at 5b88138")
    parser.add_argument("--checkpoint", type=Path, help="default: upstream seed 0")
    parser.add_argument("--output", type=Path, help="write a JSON report")
    args = parser.parse_args()
    torch.set_num_threads(1)
    Policy, MotionLib, MDP, default_joint_pos_list = load_upstream(args.upstream)
    from mimicnow.kinematics import G1Kinematics
    kin = G1Kinematics("cpu")
    path = args.checkpoint or args.upstream / "checkpoints/mimicnow_seed0.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    arch = ck["architecture"]
    policy = Policy(99, 730, hist=10, hidden=arch["policy_hidden"], encoder_hidden=arch.get("encoder_hidden"),
                    action_prior=arch["action_prior"], action_prior_rho=arch["action_prior_rho"])
    policy.load_state_dict(ck["pi"])
    policy.eval()
    policy.exact = True
    q0 = torch.tensor(default_joint_pos_list())
    checks = [compare(file, policy, kin, MotionLib, MDP, q0) for file in args.replays]
    report = dict(torch=torch.__version__, checkpoint_sha256=sha256(path.read_bytes()).hexdigest(),
                  tracked_bodies=len(kin.tracked_idx), tolerances=LIMITS, checks=checks)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
