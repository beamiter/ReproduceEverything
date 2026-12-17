"""InstantTrack and BlinkMimic training clocks on the Lux/XLA learner."""
from dataclasses import asdict
from pathlib import Path
import time

import jax

from xmimic.runtime import RunLog, freeze_gc, write_json


def train(learner, main):
    """Observe the wall budget and checkpoint boundaries at every update.

    As in both PyTorch releases, fill replay before starting the training clock.
    Lower + compile (or load) the learner *inside* that clock. The rate trigger
    still operates on windows of 50 steps, independently of the dispatch size.
    """
    cfg = learner.cfg
    run = Path(cfg.log_dir)
    meta = dict(asdict(cfg), gpus=cfg.gpus, ckpt_minutes=3.0 if main else 0.0,
                clock="after_replay_before_learner")
    write_json(run / "args.json", meta)
    consts, state = learner.init(jax.random.PRNGKey(cfg.seed))
    jax.block_until_ready(state)
    warm_start = time.monotonic()
    warm = learner.make_warmup(cfg.warmup_steps)
    state, _ = warm(consts, state)
    jax.block_until_ready(state)
    warm_s = time.monotonic() - warm_start
    print(f"warm-up: {cfg.warmup_steps} collection steps including replay compilation {warm_s:.1f} s", flush=True)
    log = RunLog(learner, cfg, time.time(), state["avg"], meta)
    jax.block_until_ready(log.test_in)
    freeze_gc()
    period = meta["ckpt_minutes"] * 60
    next_timed = period
    clock = []
    try:
        log.t0 = log.t_log = time.time()
        step = learner.make_chunk(1).lower(consts, state).compile()
        compile_s = time.time() - log.t0
        print(f"learner compile/load: {compile_s:.1f} s (included in the training clock)", flush=True)
        for it in range(1, cfg.iterations + 1):
            state, stats, avg = step(consts, state)
            stats = jax.device_get(stats)
            if int(stats["nonfinite"][-1]):
                raise ValueError(f"Nonfinite update at {it}")
            seconds = log.add(it, stats, avg) * 60
            clock.append(seconds)
            timed = period > 0 and seconds >= next_timed
            if timed:
                next_timed += period
            end = cfg.max_minutes > 0 and seconds >= cfg.max_minutes * 60
            # RunLog already saved periodic iterations and the iteration cap.
            if (timed or end) and it % cfg.ckpt_every and it < cfg.iterations:
                log.futures.append(log.pool.submit(log._ckpt, it, seconds, float(stats["sim_steps"][-1]), avg))
            if end:
                break
    finally:
        log.close()
    write_json(run / "clock.json", clock)
    write_json(run / "compile.json", dict(compile_s=compile_s, warm_s=warm_s, included_in_training=True))
    print(f"done: {len(clock)} iterations in {clock[-1] / 60:.3f} min", flush=True)
