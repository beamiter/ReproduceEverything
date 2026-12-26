#!/usr/bin/env python3
"""Fine-tune a MimicNow policy on one continuous 50 Hz MuJoCo episode.

Use a trusted upstream checkout (tested at 5b88138), PyTorch CPU, NumPy
and MuJoCo. Only the network definitions, kinematics and learning primitives
come from upstream. The CPU learner uses eager float32, a smaller dynamics
MLP, Adam, and a policy EMA starting at the first update. Metrics on fixed
training windows measure fit and imagined returns, not simulator performance.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from convert_actor import load_upstream

GAMMA, LAM = .99, .95


def unpack(rows):
    return (rows[:, :3], rows[:, 3:12].reshape(-1, 3, 3), rows[:, 12:15],
            rows[:, 15:18], rows[:, 18:47], rows[:, 47:76])


def read_replay(path):
    with np.load(path, allow_pickle=False) as data:
        states, actions, refs = [
            torch.from_numpy(np.ascontiguousarray(data[key], dtype=np.float32))
            for key in ("states", "actions", "reference")
        ]
        if "fps" in data and data["fps"].item() != 50:
            raise ValueError("expected a 50 Hz trajectory")
        future = torch.as_tensor(data["lookahead"], dtype=torch.float32) if "lookahead" in data else None
        initial_action = (torch.as_tensor(data["initial_action"], dtype=torch.float32)
                          if "initial_action" in data else torch.zeros(29))
    if (actions.ndim != 2 or actions.shape[1] != 29 or len(actions) < 2
            or states.shape != refs.shape or states.shape != (len(actions) + 1, 76)):
        raise ValueError("expected (N+1,76) states/reference and (N,29) actions, N >= 2")
    if future is not None:
        if future.ndim != 2 or future.shape[1] != 76 or len(future) > 9:
            raise ValueError("expected at most 9 extra goal frames")
        refs = torch.cat((refs, future))
    if initial_action.shape != (29,):
        raise ValueError("expected an initial_action vector of length 29")
    if not all(torch.isfinite(x).all() for x in (states, actions, refs, initial_action)):
        raise ValueError("nonfinite replay")
    for rows in (states, refs):
        r = rows[:, 3:12].reshape(-1, 3, 3)
        if (r.mT @ r - torch.eye(3)).abs().max() > 1e-4 or (torch.linalg.det(r) <= 0).any():
            raise ValueError("invalid rotation in replay")
    return unpack(states), actions, unpack(refs), initial_action


def select(state, index):
    return tuple(component[index] for component in state)


def flatten(states):
    return tuple(torch.cat(xs) for xs in zip(*states))


@torch.no_grad()
def export_world(path, wm, states, actions, xn):
    """Upstream parameter names and real inputs with model-predicted next states."""
    selected = fixed_starts(len(actions), 1, 16)
    start = select(states, selected)
    nxt = wm.step(start, actions[selected], xn[selected])
    arrays = {k: np.atleast_1d(t.numpy()) for k, t in wm.state_dict().items()}
    arrays.update(sample_states=torch.cat([s.flatten(1) for s in start], 1).numpy(),
                  sample_actions=actions[selected].numpy(),
                  sample_next=torch.cat([s.flatten(1) for s in nxt], 1).numpy())
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise FloatingPointError("nonfinite world model")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.savez(f, **arrays)


def update(optimizer, model, loss, *, actor=False):
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss, refusing to write a checkpoint")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if actor:
        torch.nn.utils.clip_grad_value_(model.parameters(), .1)
    optimizer.step()
    return norm.item()


def fixed_starts(n, window, batch):
    return torch.linspace(0, n - window, min(batch, n - window + 1)).round().long()


def fit_world(args, states, actions, kin, xn):
    from mimicnow.body_positions import BodyPositions
    from mimicnow.networks import WorldModel

    wm = WorldModel(hidden=(128, 128), semi_implicit=.625)
    opt = torch.optim.Adam(wm.parameters(), lr=1e-3)
    before, after = select(states, slice(None, -1)), select(states, slice(1, None))
    wm.in_norm.update(wm.inputs(before, actions, xn[:-1]))
    inc = wm.targets(before, after)
    wm.inc_norm.update(inc)
    wm.out_norm.update(wm.net_targets(before, after, inc))
    # Per-component lower bounds from WorldModelLearner. The body error
    # scale is the RMS displacement in one real control step.
    floors = torch.tensor([.003]*3 + [.005]*3 + [.02]*3 + [.05]*3 + [.003]*29 + [.05]*29)
    scale = torch.maximum(wm.error_std(), floors)
    body_positions = BodyPositions(kin)
    body = body_positions(states[0], states[1], states[4])
    body_scale = body.diff(dim=0).square().mean().sqrt().clamp_min(1e-3)

    def loss(start):
        # Autoregressive prediction, no teacher forcing after the initial state.
        s, predicted = select(states, start), []
        for t in range(args.window):
            s = wm.step(s, actions[start + t], xn[start + t])
            predicted.append(s)
        pred = flatten(predicted)
        idx = (start + torch.arange(1, args.window+1)[:, None]).flatten()
        err = wm.state_error(pred, select(states, idx)) / scale
        pos = body_positions(pred[0], pred[1], pred[4])
        return err.square().mean() + ((pos - body[idx]) / body_scale).square().mean()

    probe = fixed_starts(len(actions), args.window, args.batch)
    with torch.no_grad():
        initial = loss(probe).item()
    for _ in range(args.wm_steps):
        starts = torch.randint(len(actions) - args.window + 1, (args.batch,))
        update(opt, wm, loss(starts) * args.window)
    wm.requires_grad_(False).zero_grad(set_to_none=True)
    return wm, dict(wm_loss_before=initial, wm_loss_after=loss(probe).item())


@torch.no_grad()
def lambda_returns(rewards, dones, values):
    """CPU form of ordered_target_kernel. Use both target heads' mean."""
    targets = torch.empty_like(rewards)
    tail = values[-1]
    for t in reversed(range(len(rewards))):
        boot = (1 - LAM) * values[t+1] + LAM * tail
        tail = rewards[t] + GAMMA * (1 - dones[t]) * boot
        targets[t] = tail
    return targets


def fit_policy(args, policy, wm, mdp, states, actions, initial_action, xi, xn):
    from mimicnow.adjoint_clip import clip_adjoint
    from mimicnow.mdp import CRITIC_EXTRA, INV_DIM
    from mimicnow.networks import TwinCritic
    from mimicnow.policy_average import PolicyAverage
    from mimicnow.self_collision import LegClearance, Admissibility, SumCost

    n, h = len(actions), args.horizon
    prev = torch.cat((initial_action[None], actions))
    refs = mdp.motion
    frames = torch.arange(n + 1)
    obs = mdp.obs(states, prev, xi, frames)
    goals = refs.goal(frames, 10)
    clearance = SumCost(LegClearance("cpu", .05, 1.),
                        Admissibility("cpu", refs, .01, .1, skip_leg_pairs=True, floor=.01))
    critic = TwinCritic(INV_DIM + CRITIC_EXTRA + goals.size(-1), smoothness=.001)
    target = copy.deepcopy(critic).requires_grad_(False)
    v_opt = torch.optim.Adam(critic.parameters(), lr=6e-4)
    pi_opt = torch.optim.Adam([dict(params=policy.enc.parameters(), lr=.1 * args.actor_lr),
                               dict(params=policy.dec.parameters(), lr=args.actor_lr)])
    ema = PolicyAverage(policy, decay=.5 ** (1/150), start_seconds=0)

    def features(s, f):
        return torch.cat((mdp.critic_features(s, f, xn[f]), goals[f]), -1)

    def imagine(pi, start, noise):
        # All starts have a complete H-step future. At the head of the clip
        # left-pad the history with the first observation, as in evaluation.
        hist = obs[(start[:, None] + torch.arange(1 - pi.hist, 1)).clamp_min(0)]
        if noise:
            hist = mdp.add_noise(hist)
        s, ap = select(states, start), prev[start]
        steps, acts, previous = [s], [], []
        for t in range(h):
            if t:
                *parts, hist, ap = clip_adjoint(3., *s, hist, ap)
                s = tuple(parts)
            f = start + t
            previous.append(ap)
            a = pi(hist, goals[f])
            s = wm.step(s, a, xn[f])
            o = mdp.obs(s, a, xi[f+1], f+1)
            hist = torch.cat((hist[:, 1:], (mdp.add_noise(o) if noise else o)[:, None]), 1)
            steps.append(s)
            acts.append(a)
            ap = a

        seq = (start + torch.arange(h+1)[:, None]).flatten()
        after, f = flatten(steps[1:]), seq[len(start):]
        r = mdp.reward(after, f, torch.cat(acts), torch.cat(previous)).view(h, -1)
        d = mdp.soft_termination(after, f).view(h, -1)
        cost = clearance.cost(after, f).view(h, -1)
        alive = (1 - d).cumprod(0)
        weights = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
        discount = GAMMA ** torch.arange(h, dtype=r.dtype)[:, None]
        objective = (discount * weights * (r-cost)).sum(0)
        if not noise:
            # A comparable probe omits the changing critic bootstrap.
            return objective.mean().item(), cost.mean().item()
        objective += (GAMMA ** h) * alive[-1] * critic.actor_value(features(s, start+h))
        with torch.no_grad():
            x = features(flatten(steps), seq).reshape(h+1, len(start), -1)
        return -objective.mean(), x, r.detach(), d.detach()

    probe = fixed_starts(n, h, args.batch)
    with torch.no_grad():
        initial, cost = imagine(policy, probe, False)
    metrics = []
    for _ in range(args.actor_steps):
        critic.requires_grad_(False)
        loss, x, rewards, dones = imagine(policy, torch.randint(n-h+1, (args.batch,)), True)
        norm = update(pi_opt, policy, loss, actor=True)
        ema.update_gated(policy, 0., torch.tensor(True))
        critic.requires_grad_(True)
        critic.norm.update(x)
        target.norm.load_state_dict(critic.norm.state_dict())
        # No clearance term in critic targets. Bootstrap with Polyak weights.
        y = lambda_returns(rewards, dones, target(x))
        v_loss = critic.loss(x[:-1].flatten(0, 1), y.flatten())
        update(v_opt, critic, v_loss)
        with torch.no_grad():
            for dst, src in zip(target.parameters(), critic.parameters()):
                dst.lerp_(src, .005)
        metrics.append(dict(actor_loss=loss.item(), critic_loss=v_loss.item(), actor_grad_norm=norm))
    result = ema.inference_policy(policy)
    final, end_cost = imagine(result, probe, False)
    return result, dict(imagined_return_before=initial, imagined_return_after=final,
                        clearance_before=cost, clearance_after=end_cost, updates=metrics,
                        ema_averaged_updates=ema.averaged_updates)


def run(args):
    import mujoco  # noqa: F401 (required by G1Kinematics)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    states, actions, refs, initial_action = read_replay(args.replay)
    n = len(actions)
    if min(args.window, args.horizon) < 2 or max(args.window, args.horizon) > n:
        raise ValueError("both --window and --horizon must be between 2 and the number of transitions")
    Policy, MotionLib, MDP, default_q = load_upstream(args.upstream)
    from mimicnow.kinematics import G1Kinematics
    from mimicnow.mdp import normalize_xi

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    arch = ck["architecture"]
    if (arch["hist"], arch["goal_frames"], arch["obs_dim"], arch["z_dim"]) != (10, 10, 99, 32):
        raise ValueError("expected a published MimicNow architecture")
    pi = Policy(99, 730, hidden=arch["policy_hidden"], encoder_hidden=arch.get("encoder_hidden"),
                action_prior=arch["action_prior"], action_prior_rho=arch["action_prior_rho"])
    pi.load_state_dict(ck["pi"])
    if not pi.symmetric:
        raise ValueError("expected a reflection-equivariant policy")
    # The upstream MotionLib constructor allocates a full GPU motion store.
    # Install a single resident CPU clip and retain all original FK/goal code.
    motion = MotionLib.__new__(MotionLib)
    motion.kin = G1Kinematics("cpu")
    motion.root_p, motion.root_R, motion.root_v, motion.root_w, motion.q, motion.qd = refs
    motion.clip_id = torch.zeros(len(motion.q), dtype=torch.long)
    motion.clip_end = torch.tensor([len(motion.q) - 1])
    mdp = MDP(motion.kin, motion, torch.tensor(default_q()))
    xi = torch.zeros(n+1, 33)
    xi[:, 0] = 1.
    xn = normalize_xi(xi)
    wm, world_report = fit_world(args, states, actions, motion.kin, xn)
    policy, actor_report = fit_policy(args, pi, wm, mdp, states, actions, initial_action, xi, xn)
    sd = policy.state_dict()
    if not all(torch.isfinite(v).all() for v in sd.values()):
        raise FloatingPointError("nonfinite EMA policy")
    delta = sum((v-ck["pi"][k]).square().sum() for k, v in sd.items()).sqrt().item()
    report = dict(seed=args.seed, base_seed=ck["seed"], transitions=n, batch=args.batch,
                  lookahead=len(motion.q) - n - 1,
                  horizon=args.horizon, window=args.window, wm_steps=args.wm_steps,
                  actor_steps=args.actor_steps, actor_lr=args.actor_lr, parameter_delta_l2=delta,
                  **world_report, **actor_report)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.world:
        export_world(args.world, wm, states, actions, xn)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(architecture=arch, pi=sd, seed=args.seed, policy_source="cpu_finetune_ema",
                    args=dict(goal_frames=10, hist=10, start_gap=.01), training=report), args.output)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "replay", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--world", type=Path, help="export trained dynamics and verification samples as NPZ")
    parser.add_argument("--wm-steps", type=int, default=40)
    parser.add_argument("--actor-steps", type=int, default=4)
    parser.add_argument("--actor-lr", type=float, default=1e-5)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.wm_steps, args.actor_steps, args.batch, args.threads) < 1 or not 0 < args.actor_lr < 1:
        parser.error("expected positive steps, batch, threads, and 0 < --actor-lr < 1")
    paths = [p for p in (args.replay, args.checkpoint, args.output, args.report, args.world) if p]
    if len(set(p.resolve() for p in paths)) != len(paths):
        parser.error("input and output paths must be distinct")
    run(args)
