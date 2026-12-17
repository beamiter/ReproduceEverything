"""Exercise active probes and the two-stage schedule without running physics."""
import argparse
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np


def check(root):
    sys.path.insert(0, str(root / "xmimic"))
    from instant import InstantConfig, InstantTrack, select_tiles, age_tiles

    trainer = object.__new__(InstantTrack)
    trainer.cfg = InstantConfig()
    schedule = jax.jit(trainer.pi_mult)
    rates = [float(schedule(t, d)) for t, d in [(900, -1), (1000, 1000), (1150, 1000),
                                                (1300, 1000), (2800, 1000), (4300, 1000), (5600, 1000)]]
    np.testing.assert_allclose(rates, [4, 4, 2.5, 1, 0.55, 0.1, 0.1], atol=1e-6)
    score = jnp.zeros(1489, jnp.float32)
    age = jax.random.permutation(jax.random.key(0), score.size) + 2**20
    select = jax.jit(lambda s, a: select_tiles(s, a, trainer.cfg.eprobe_active))
    visited = set()
    for i in range(9):
        chosen = select(score, age)
        ids = np.asarray(chosen).tolist()
        assert len(set(ids)) == len(ids) == 372
        if i > 0:
            assert len(set(ids[:186]).intersection(previous)) == 186
        visited.update(ids)
        previous = set(ids)
        score, age = age_tiles(score, age, chosen, jnp.arange(372), 0.7)
        assert not jnp.any(age[chosen])
    assert len(visited) == 1489
    # Fewer failures than slots, no repeats, and no score-based starvation.
    s = jnp.array([0., 0., 0.1, 0., 0., 0.])
    a = jnp.array([6, 4, 5, 7, 8, 0])
    np.testing.assert_array_equal(select_tiles(s, a, 4), [2, 4, 3, 0])
    print("InstantTrack schedule, failure priority, age and all 1489 tiles verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    check(p.parse_args().sources.resolve())
