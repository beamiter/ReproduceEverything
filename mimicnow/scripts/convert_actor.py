#!/usr/bin/env python3
"""Convert a compatible MimicNow actor to NPZ and optionally add CPU PyTorch oracle data.

The ten published .pt files can be used directly in Julia without this script.
Use --upstream with a trusted checkout of wangyenjen/MimicNow at 5b88138.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import torch


def load_upstream(root):
    """Import the original actor, observation and goal code without launching Isaac Lab."""
    root = Path(root).resolve()
    if not (root / "mimicnow/networks.py").is_file():
        raise ValueError(f"missing upstream code in {root}")
    # robot.py constructs G1_CFG when imported. Only the simulator configuration
    # constructors are replaced. The motor tables and network code run unchanged.
    class ArticulationCfg(SimpleNamespace):
        InitialStateCfg = SimpleNamespace

    stubs = {}
    if "isaaclab" not in sys.modules:
        sim = SimpleNamespace(UsdFileCfg=SimpleNamespace, RigidBodyPropertiesCfg=SimpleNamespace,
                              ArticulationRootPropertiesCfg=SimpleNamespace)
        stubs = {"isaaclab": SimpleNamespace(sim=sim), "isaaclab.sim": sim,
                 "isaaclab.actuators": SimpleNamespace(ImplicitActuatorCfg=SimpleNamespace),
                 "isaaclab.assets": SimpleNamespace(ArticulationCfg=ArticulationCfg)}
    try:
        import mujoco  # noqa: F401 (kinematics imports it, obs and goal do not use it)
    except ImportError:
        stubs["mujoco"] = ModuleType("mujoco")
    sys.path.insert(0, str(root))
    sys.modules.update(stubs)
    try:
        from mimicnow.networks import Policy
        from mimicnow.motion import MotionLib
        from mimicnow.mdp import MDP
        from mimicnow.robot import default_joint_pos_list
    finally:
        for name in stubs:
            del sys.modules[name]
        sys.path.pop(0)
    return Policy, MotionLib, MDP, default_joint_pos_list


@torch.no_grad()
def oracle(ck, upstream):
    """Exercise both interior and end-clamped reference windows and nonzero offsets."""
    Policy, MotionLib, MDP, default_joint_pos_list = load_upstream(upstream)
    from mimicnow.rotations import so3_exp

    arch = ck["architecture"]
    policy = Policy(99, 730, hist=10, hidden=arch["policy_hidden"],
                    action_prior=arch["action_prior"], action_prior_rho=arch["action_prior_rho"])
    policy.load_state_dict(ck["pi"])
    policy.eval()
    policy.exact = True
    n = 23
    rng = torch.Generator().manual_seed(2026)
    q0 = torch.tensor(default_joint_pos_list())

    def rnd(width):
        return torch.randn(n, width, generator=rng)

    def states():
        p = rnd(3).cumsum(0) * .015 + torch.tensor([0., 0., .76])
        return p, so3_exp(rnd(3) * .3), rnd(3), rnd(3), q0 + rnd(29) * .2, rnd(29) * 2

    # Bypass the GPU-resident motion store allocation. The methods themselves
    # work on CPU tensors, just like the deterministic evaluator on CUDA.
    motion = MotionLib.__new__(MotionLib)
    refs = states()
    motion.root_p, motion.root_R, motion.root_v, motion.root_w, motion.q, motion.qd = refs
    motion.clip_id = torch.zeros(n, dtype=torch.long)
    motion.clip_end = torch.tensor([n - 1])
    mdp = MDP.__new__(MDP)
    mdp.motion, mdp.default_q = motion, q0
    sim = states()
    prev = rnd(29)
    prev[0] = 0
    xi = rnd(33) * .01
    frame = torch.arange(n)
    obs = mdp.obs(sim, prev, xi, frame)
    goal = motion.goal(frame, 10)
    hist = obs[torch.clamp_min(frame[:, None] + torch.arange(-9, 1), 0)]
    action = policy(hist, goal)
    target = q0 + xi[:, 1:30] + policy.prior.alpha * action
    return dict(ref=torch.cat([x.flatten(1) for x in refs], 1), sim=torch.cat([x.flatten(1) for x in sim], 1),
                prev=prev, offset=xi[:, 1:30], obs=obs, goal=goal, action=action, target=target)


def convert(checkpoint_path, output_path, upstream=None):
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    arch = ck["architecture"]
    expected = dict(obs_dim=99, hist=10, goal_frames=10, z_dim=32, action_prior="reference_pd",
                    action_prior_rho=.25, policy_hidden=[2048, 1024, 512, 256])
    if any(arch[k] != v for k, v in expected.items()) or arch.get("encoder_hidden") not in (None, arch["policy_hidden"]):
        raise ValueError("checkpoint architecture differs from the MimicNow release")
    if not bool(ck["pi"].get("symmetric_policy", False)):
        raise ValueError("expected the symmetric MimicNow actor")
    tensors = {k: np.atleast_1d(v.detach().numpy()) for k, v in ck["pi"].items()}
    if upstream is not None:
        tensors.update({"oracle_" + k: v.numpy() for k, v in oracle(ck, upstream).items()})
    np.savez(output_path, seed=np.array([ck["seed"]], np.int64), **tensors)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", type=Path, help="trusted upstream directory, enables oracle samples")
    args = parser.parse_args()
    convert(args.checkpoint, args.output, args.upstream)
