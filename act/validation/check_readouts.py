"""Refit ACT readouts with NumPy/SciPy, then independently replay every control with Gym ALOHA."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.linalg import cho_factor, cho_solve


METHODS = ("raw", "shared", "query", "phase", "mean")
RIDGES = (1.0, 1e-2, 1e-4, 1e-6, 1e-8)
SEEDS = list(range(9000, 9012)) + list(range(15000, 15012))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_arrays(path, config):
    shapes = {"raw.weight": (14, 512), "raw.bias": (14,), "action.mean": (14,), "action.std": (14,)}
    for split, count in (("train", config["demos"]), ("valid", config["validation"])):
        for kind, width in (("h", 512), ("a", 14)):
            shapes[f"{split}.{kind}"] = (count, 3, 100, width)
    arrays = {}
    with ZipFile(path) as z:
        require(sorted(z.namelist()) == sorted(k + ".f32" for k in shapes), "Feature archive entries")
        for k, shape in shapes.items():
            x = np.frombuffer(z.read(k + ".f32"), "<f4").reshape(shape)
            require(np.isfinite(x).all(), f"Invalid {k}")
            arrays[k] = x
    require((arrays["action.std"] > 0).all(), "Invalid action scale")
    return arrays


def fit(x, y, ridge):
    """Samples in rows. Center before solving so the intercept is never penalized."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    mx, my = x.mean(0), y.mean(0)
    x -= mx
    y -= my
    n, d = x.shape
    # Match Julia's upper-triangular Cholesky factorization. A general
    # pivoted solve can shift the smallest-ridge training error in Float32.
    if n >= d:
        w = cho_solve(cho_factor(x.T @ x + ridge * np.eye(d)), x.T @ y)
    else:
        w = x.T @ cho_solve(cho_factor(x @ x.T + ridge * np.eye(n)), y)
    bias = my - mx @ w
    w, bias = w.astype(np.float32), bias.astype(np.float32)
    return lambda inputs: inputs @ w + bias


def predictor(key, data, ridge):
    x, y = data["train.h"], data["train.a"]
    if key == "mean":
        actions = y.mean(0, dtype=np.float64).astype(np.float32)
        return lambda h: np.broadcast_to(actions, (*h.shape[:-1], 14))
    if key == "phase":
        # Three separate regressions. Never average across demonstrations or phases.
        pooled = x.mean(2, dtype=np.float64).astype(np.float32)
        heads = [fit(pooled[:, j], y[:, j].reshape(len(x), -1), ridge) for j in range(3)]

        def phase(h):
            p = h.mean(2, dtype=np.float64).astype(np.float32)
            blocks = [head(p[:, j]).reshape(len(h), 100, 14) for j, head in enumerate(heads)]
            return np.stack(blocks, axis=1)
        return phase
    if key == "query":
        heads = [fit(x[:, :, i].reshape(-1, 512), y[:, :, i].reshape(-1, 14), ridge)
                 for i in range(100)]
        return lambda h: np.stack([head(h[:, :, i]) for i, head in enumerate(heads)], axis=2)
    mean, std = data["action.mean"], data["action.std"]
    if key == "raw":
        return lambda h: (h @ data["raw.weight"].T + data["raw.bias"]) * std + mean
    require(key == "shared", "Unknown readout")
    target = (y - mean) / (std + np.float32(1e-8))
    head = fit(x.reshape(-1, 512), target.reshape(-1, 14), ridge)
    return lambda h: head(h) * std + mean


def check_fits(report, data):
    peak = selected = 0
    for method in report["methods"]:
        key = method["method"]
        rows = method["sweep"]
        require(tuple(r["ridge"] for r in rows) == ((None,) if key in ("raw", "mean") else RIDGES),
                f"{key} ridge grid")
        require(method["best"] == min(rows, key=lambda r: r["validation"]["mae"]), f"{key} selection")
        validation = []
        for row in rows:
            predict = predictor(key, data, row["ridge"])
            for kind, split in (("train", "train"), ("validation", "valid")):
                err = np.abs(predict(data[split + ".h"]) - data[split + ".a"])
                actual = np.r_[err.mean(dtype=np.float64), err.mean((0, 2, 3), dtype=np.float64)]
                saved = np.array([row[kind]["mae"], *row[kind]["phase_mae"]])
                require(saved.shape == (4,), f"{key} phase count")
                if kind == "validation":
                    validation.append(actual[0])
                # With near-zero regularization the shared 512-by-512 normal
                # equations are ill-conditioned. Keep the chosen fit strict.
                rtol = 5e-4 if key == "shared" and row["ridge"] == 1e-8 and row != method["best"] else 0
                np.testing.assert_allclose(actual, saved, atol=1e-5, rtol=rtol,
                                           err_msg=f"{key} {row['ridge']} {split}")
                delta = float(abs(actual - saved).max())
                peak = max(peak, delta)
                if row == method["best"]:
                    selected = max(selected, delta)
        require(rows[int(np.argmin(validation))] == method["best"], f"{key} NumPy selection")
    return dict(max_mae_difference=peak, max_selected_difference=selected)


def contact_windows(env, ids, row, frames):
    """Return inclusive intervals, counting the first post-action state as step one."""
    from check_handoff import verify_episode
    physics = env._env.physics
    cube, left, excluded = ids
    right = excluded - {physics.model.name2id("table", "geom")}
    events = ("right", "lift", "right_lift", "both_hands", "score4", "left_only")
    samples = []

    def collect(step, reward, held):
        pairs = physics.data.contact.geom[:physics.data.ncon]
        touched = set(pairs[pairs[:, 0] == cube, 1]) | set(pairs[pairs[:, 1] == cube, 0])
        grip = right <= touched
        high = physics.data.qpos[18] > 0.1
        samples.append((grip, high, grip and high, grip and left <= touched, reward == 4, held))

    verify_episode(env, ids, row, frames, on_step=collect)
    for event, flags in zip(events, zip(*samples), strict=True):
        changes = np.flatnonzero(np.diff(np.array((False, *flags, False), dtype=int)))
        for first, last in changes.reshape(-1, 2):
            yield event, first + 1, last, last - first


def replay(path, report, data, windows):
    from check_handoff import AlohaEnv, finger_ids, verify_episode
    env = AlohaEnv(task="transfer_cube", obs_type="pixels_agent_pos")
    task = env._env.task
    task.get_observation = lambda p: {"qpos": task.get_qpos(p), "images": {"top": np.empty(0)}}
    ids = finger_ids(env._env.physics)
    baseline = None if data is None else predictor("mean", data, None)(data["valid.h"][:1]).reshape(300, 14)
    intervals = []
    results = {}
    try:
        with ZipFile(path) as z:
            names = [f"{k}/{s}.f32" for k in METHODS for s in SEEDS]
            require(sorted(z.namelist()) == sorted(names), "Unexpected trajectories")
            for model in report["methods"]:
                key = model["method"]
                rows = model["episodes"]
                require([r["seed"] for r in rows] == SEEDS, f"{key} test seeds")
                for row in rows:
                    name = f"{key}/{row['seed']}.f32"
                    frames = np.frombuffer(z.read(name), "<f4").reshape(301, 38)
                    if key == "mean":
                        if baseline is None:
                            # Without the feature archive only cross-seed identity can be checked.
                            baseline = frames[1:, 23:37].copy()
                        np.testing.assert_array_equal(frames[1:, 23:37], baseline)
                    np.testing.assert_allclose(frames[101:, 18].max(), row["max_height"], atol=1e-6, rtol=0)
                    if windows is None:
                        verify_episode(env, ids, row, frames)
                    else:
                        for interval in contact_windows(env, ids, row, frames):
                            intervals.append((report["updates"], key, row["seed"], *interval))
                results[key] = dict(episodes=len(rows), successes=sum(r["success"] for r in rows),
                                    left_holds=sum(r["left_hold"] for r in rows))
    finally:
        env.close()
    if windows is not None:
        with windows.open("x", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(("updates", "method", "seed", "event", "start", "end", "steps"))
            writer.writerows(intervals)
    return results


def verify(directory, fits_only, replay_only=False, windows=None):
    report = json.loads((directory / "comparison.json").read_text())
    config = report["config"]
    require(config["normalized"] and config["mujoco"] == "3.3.7", "Wrong training mode")
    require(1 <= config["demos"] <= 1000 and 1 <= config["validation"] <= 1000, "Invalid splits")
    require(report["updates"] == 3 * config["demos"] * report["epoch"] > 0, "Update count")
    require(tuple(m["method"] for m in report["methods"]) == METHODS, "Expected five readouts")
    kinds = (["features"] if not replay_only else []) + (["trajectories"] if not fits_only else [])
    for kind in kinds:
        digest = hashlib.sha256((directory / f"{kind}.zip").read_bytes()).hexdigest()
        require(digest == report[f"{kind}_sha"], f"{kind} digest mismatch")
    result = dict(updates=report["updates"])
    data = None
    if not replay_only:
        data = read_arrays(directory / "features.zip", config)
        result.update(check_fits(report, data))
    if not fits_only:
        result["methods"] = replay(directory / "trajectories.zip", report, data, windows)
        result["verified_steps"] = len(METHODS) * len(SEEDS) * 300
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay-only", action="store_true", help="verify archived trajectories without features")
    mode.add_argument("--fits-only", action="store_true", help="check the recorded features without MuJoCo")
    parser.add_argument("--windows", type=Path, help="write contact intervals to a new CSV after replay")
    args = parser.parse_args()
    if args.windows is not None and (args.fits_only or args.windows.exists()):
        parser.error("--windows requires physics replay and a new output path")
    result = verify(args.directory, args.fits_only, args.replay_only, args.windows)
    print(json.dumps(result, indent=2, allow_nan=False))
