"""InstantTrack v1.4 semantics on the XLA tracking simulator.

The dependency graph fixes which version of each parameter and observation is
visible to each update. XLA controls scheduling on the device. This does not
depend on PyTorch's CUDA streams or a host synchronization for tile selection.
"""
from copy import copy
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from xmimic import buffer, nets
from xmimic.config import Config
from xmimic.fast import FastXMimic
from xmimic.mdp import unflatten_state
from xmimic.motion import CONTROL_DT


@dataclass
class InstantConfig(Config):
    eprobe_active: int = 372
    eprobe_async: int = 10
    pi_anneal_len: int = 3000
    pi_anneal_min: float = 0.1
    njmax: int = 500


def select_tiles(score, age, count):
    """At most half the slots by failed-sweep score, then longest unseen."""
    if count == score.size:
        return jnp.arange(count, dtype=jnp.int32)
    n_hot = jnp.minimum(jnp.sum(score > 0), count // 2)
    order = jnp.argsort(score, descending=True, stable=True)
    is_hot = jnp.zeros_like(score, dtype=bool).at[order].set(jnp.arange(score.size) < n_hot)
    oldest = jnp.argsort(jnp.where(is_hot, -1, age), descending=True, stable=True)
    slot = jnp.arange(count, dtype=jnp.int32)
    return jnp.where(slot < n_hot, order[:count], oldest[jnp.maximum(slot - n_hot, 0)])


def age_tiles(score, age, selected, failures, decay):
    score = (score * decay).at[selected].add((failures >= 0).astype(score.dtype))
    return score, (age + 1).at[selected].set(0)


class InstantTrack(FastXMimic):
    def make_probe_tiles(self):
        super().make_probe_tiles()
        self.P = min(self.P, self.cfg.eprobe_active)
        if self.P <= 0:
            raise ValueError("InstantTrack requires a positive active probe count")

    def init(self, key):
        consts, state = super().init(key)
        count = len(self.ep_tile)
        age = jax.random.permutation(jax.random.fold_in(key, 13), count).astype(jnp.int32)
        state["ep"].update(tile_age=age + (1 << 20), tile_score=jnp.zeros(count, jnp.float32),
                           selected=jnp.arange(self.P, dtype=jnp.int32))
        state["bootstrap"] = jax.tree.map(jnp.copy, (state["critic"], state["critic_b"]))
        print(f"InstantTrack: {self.P} active worlds / {count} tiles", flush=True)
        return consts, state

    def eprobe_control(self, consts, carry, it, key):
        ep, c = carry["ep"], self.cfg
        done = ep["pending"] & (ep["left"] == 0)
        score, age = age_tiles(ep["tile_score"], ep["tile_age"], ep["selected"], ep["fail_f"], c.eprobe_decay)
        score = jnp.where(done, score, ep["tile_score"])
        age = jnp.where(done, age, ep["tile_age"])
        launch = (it >= c.eprobe_start) & (it % c.eprobe_every == 0) & (ep["left"] == 0)
        selected = jax.lax.cond(launch, lambda: select_tiles(score, age, self.P), lambda: ep["selected"])
        # Reuse the upstream sweep's frame limits and distribution over *all*
        # reset bins. Only the active tile array changes. Never retain a tracer.
        sweep = copy(self)
        sweep.ep_tile = jnp.asarray(self.ep_tile)[selected]
        out = super(InstantTrack, sweep).eprobe_control(consts, carry, it, key)
        return {**out, "ep": dict(out["ep"], selected=selected, tile_age=age, tile_score=score)}

    def pi_mult(self, it, decay_at):
        ramp = super().pi_mult(it, decay_at)
        elapsed = it - decay_at - self.cfg.lr_decay_len
        t = jnp.clip(elapsed / self.cfg.pi_anneal_len, 0, 1)
        floor = self.cfg.pi_anneal_min
        tail = floor + 0.5 * (1 - floor) * (1 + jnp.cos(jnp.pi * t))
        return jnp.where((decay_at >= 0) & (elapsed >= 0), tail, ramp)

    def policy_grads(self, carry, *args):
        # Bootstrap with the critic at the start of the preceding iteration.
        # The critic regression still reads the latest live parameters.
        v, norm = carry["bootstrap"]
        return super().policy_grads(dict(carry, critic=v, critic_b=norm), *args)

    def collect_step(self, consts, carry, key):
        if "actor_norm" not in carry:  # warm-up
            return super().collect_step(consts, carry, key)
        motion, env = consts["motion"], carry["env"]
        sense, noise, reset = jax.random.split(key, 3)
        obs = self.sim.observe(motion, env, sense)
        hist = carry["obs_hist"]
        hist = jnp.where((env["ep_step"] == 0)[:, None, None], obs[:, None],
                         jnp.concatenate([hist[:, 1:], obs[:, None]], axis=1))
        goal = motion.goal(env["f"], self.cfg.goal_frames)
        a = nets.pi_apply(carry["pi"], carry["actor_norm"], hist, goal, self.ref)
        a = jnp.clip(a + self.cfg.action_noise * jax.random.normal(noise, a.shape), -20, 20)
        env, transition = self.sim.step_core(consts["model"], motion, env, a)
        env, tail = self.sim.step_tail(motion, env, transition, reset)
        before = unflatten_state(transition["s"])
        after = unflatten_state(transition["s1"])
        xi = self.layout.normalize(transition["xi"])
        samples = dict(in_norm=nets.wm_inputs(before, transition["a"], xi),
                       out_norm=nets.wm_targets(before, after, CONTROL_DT),
                       inc_norm=nets.increments(before, after))
        wm_b = {k: nets.rn_update(carry["wm_b"][k], v) for k, v in samples.items()}
        pi_b = dict(obs_norm=nets.rn_update(carry["pi_b"]["obs_norm"], obs),
                    goal_norm=nets.rn_update(carry["pi_b"]["goal_norm"], goal))
        new = dict(carry, env=env, obs_hist=hist, buf=buffer.add(carry["buf"], transition),
                   pi_b=pi_b, wm_b=wm_b, sim_steps=carry["sim_steps"] + self.cfg.num_envs)
        return new, dict(tail, r=transition["r"].mean() / 0.1)

    def iteration(self, consts, carry, _):
        it = carry["it"]
        key, actor, model, policy, probe = jax.random.split(carry["key"], 5)
        state = self.eprobe_tick(consts, carry, it, probe)
        lr = self.lr_at(it.astype(jnp.float32))
        pi_lr = lr * self.pi_mult(it, state["decay_at"])
        credit = state["step_acc"] + 1 / self.cfg.utd
        n = jnp.floor(credit).astype(jnp.int32)

        # No update reads another branch's outputs. Collection becomes visible
        # to both learners at the next iteration, including its new normalizers.
        wm, wstats = self.wm_updates(state, model, lr)
        pi, pstats = self.policy_update(consts, state, policy, lr, pi_lr)
        actor_state = dict(state, actor_norm=state["pi_b"])
        collected, cstats = self.collect(consts, actor_state, actor, n)
        new = dict(pi, wm=wm["wm"], opt_wm=wm["opt_wm"], key=key, step_acc=credit-n,
                   bootstrap=(state["critic"], state["critic_b"]), it=it+1)
        for field in ("env", "obs_hist", "buf", "pi_b", "wm_b", "sim_steps"):
            new[field] = collected[field]
        new = self.decay_tick(new, it, cstats)
        stats = dict(**pstats, **cstats, lr=lr, pi_lr=pi_lr, wm=wstats["wm"][-1], wm8=wstats["wm8"][-1],
                     n_coll=n.astype(jnp.float32), sim_steps=new["sim_steps"],
                     decay_at=new["decay_at"].astype(jnp.float32), nonfinite=new["nonfinite"].astype(jnp.float32),
                     ep_n_fail=new["ep"]["n_fail"].astype(jnp.float32), ep_left=new["ep"]["left"].astype(jnp.float32))
        return new, stats
