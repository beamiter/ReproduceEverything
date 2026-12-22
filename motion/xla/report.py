"""Validate release checkpoint coverage and derive the official time-to-target metrics."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


def check(condition, message):
    if not condition:
        raise ValueError(message)


def expected_networks(method):
    """Input, hidden and output sizes of the released single-card models."""
    if method == "nablamimic":
        return {"680x2048x1024x512x256x32", "968x2048x1024x512x256x29", "825x256x128x1"}
    if method == "xsoma":
        return {"100x512x256x128x29", "200x512x512x512x70"}
    if method == "xsoma2":
        return {"100x512x256x128x29", "200x512x512x70", "xsoma.fused_rms"}
    common = {"1022x2048x1024x512x256x29", "133x1024x1024x1024x70", "914x256x128x1"}
    if method == "xmimic2":
        return common | {"730x1024x512x256x32", "xmimic.fused_rms"}
    check(method in {"xmimic", "instanttrack", "blinkmimic"}, "Unknown learner")
    return common | {"730x2048x1024x512x256x32"}


def validate_lux(method, audit):
    check(audit["backend"] == "gpu", "Expected GPU training")
    missing = expected_networks(method) - {k for k, v in audit["networks"].items() if v > 0}
    check(not missing, f"Missing Lux networks or native fusions: {missing}")
    required = {"affine_bf16", "vjp_bf16"}
    if method != "nablamimic":
        required |= {"elu", "elu_vjp"}
    if method != "xsoma2":  # v2 XSoma uses a fused RMSNorm + SiLU kernel
        required |= {"silu", "silu_vjp"}
    missing = required - {k for k, v in audit["lowerings"].items() if v > 0}
    check(not missing, f"Missing Lux forward or VJP graphs: {missing}")


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def recipe_digest(run, method):
    """Group only identical hyperparameters, ignoring paths and replicate IDs."""
    if method == "nablamimic":
        import tomllib
        cfg = tomllib.loads((run / "config.resolved.toml").read_text())
        del cfg["run"]["seed"]
    else:
        cfg = read(run / ("config.json" if method.startswith("xsoma") else "args.json"))
        for key in ("seed", "log_dir", "jax_cache"):
            cfg.pop(key, None)
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_curve(rows):
    check(bool(rows), "No evaluated checkpoints")
    previous = 0
    step = 0
    for r in rows:
        check(all(math.isfinite(x) for x in r.values() if isinstance(x, (int, float))), "Nonfinite evaluation")
        check(r["seconds"] > previous, "Checkpoint time is repeated or out of order")
        check(r["iteration"] > step, "Checkpoint iteration is repeated or out of order")
        previous = r["seconds"]
        step = r["iteration"]


def held(rows, passed, spacing=None, count=3):
    """First qualifying checkpoint, number of later dips, and first stable tail."""
    validate_curve(rows)
    check(count >= 1, "Hold length must be positive")
    ok = [passed(r) for r in rows]

    def qualifies(i):
        if not all(ok[i:i+count]):
            return False
        if spacing:
            start = rows[i]["iteration"]
            return start % spacing == 0 and all(
                rows[i+j]["iteration"] == start + j * spacing for j in range(1, count))
        return True

    starts = [i for i in range(len(rows) - count + 1) if qualifies(i)]
    first = starts[0] if starts else None
    lasting = next((i for i in starts if all(ok[i:])), None)
    return dict(held_from=rows[first] if first is not None else None,
                later_dips=ok[first:].count(False) if first is not None else None,
                sustained_from=rows[lasting] if lasting is not None else None, last=rows[-1])


def xsoma(run):
    cfg = read(run / "config.json")
    launch = read(run / "launch.json")
    v2 = launch["method"] == "xsoma2"
    control = launch.get("protocol")
    check(control is None or control == ("strict" if v2 else "matched"), "Wrong XSoma clock")
    fine = control is not None or (v2 and cfg["minutes"] < 2)
    log = lines(run / "log.jsonl")
    path = run / "eval.jsonl"
    rows = lines(path)
    files = sorted((run / "ckpt").glob("*.npz"))
    check(len(files) == len(rows) > 0, "XSoma checkpoint coverage mismatch")
    check(cfg["terrain"] == "mix" and cfg["terrain_scale"] == .5 and cfg["preset"] == "fast_sac" and cfg["eval_n"] == 0,
          "Unexpected training task or inline evaluation")
    check(cfg["seed"] == launch["seed"] and cfg["layout"] == "1GPU"
          and cfg["num_envs"] == (2048 if v2 else 4096) and cfg["horizon"] == 48, "Wrong XSoma training recipe")
    if v2:
        start, prime = (0, 0) if control else (1, 20)
        check(cfg["physics"] == "nabla" and cfg["track_dense"] == .3 and cfg["prime"] == prime
              and cfg["lib_start"] == start and not cfg["warm_learn"] and cfg["first_calls"] == "off",
              "Wrong XSoma v2 best1 clock")
    check(cfg["ckpt_minutes"] == (.001 if control else 0 if fine else .25)
          and cfg["log_every"] == (25 if fine else 50),
          "Wrong XSoma checkpoint grid")
    check(log[-1]["train_s"] >= 60 * cfg["minutes"], "Incomplete training budget")
    check(all(r["nonfinite"] == r["diverged"] == r["nonfinite_env"] == 0 for r in log), "Nonfinite training")
    schedule = []
    last = 0
    for i, record in enumerate(log, 1):
        check(record["it"] == i * cfg["log_every"], "Missing XSoma training log entry")
        if record["train_s"] - last >= 60 * cfg["ckpt_minutes"] or record["train_s"] >= 60 * cfg["minutes"]:
            schedule.append(record)
            last = record["train_s"]
    check(len(schedule) == len(files), "Missing scheduled XSoma checkpoint")
    if fine:
        check(len(schedule) == len(log), "Expected all logged policies in the XSoma fine grid")
    # Match tools/make_figures.py::training_seconds, including its fallback for
    # versions that only record wall_s in eval.jsonl. Keep both clocks.
    startup = median(r["wall_s"] - r["train_s"] for r in log)
    has_train_s = all("train_s" in r for r in rows)
    curve = []
    for i, (f, r) in enumerate(zip(files, rows, strict=True)):
        m = read(f.with_suffix(".json"))
        check(all(m[k] == schedule[i][k] for k in ("it", "train_s", "env_steps")), "Checkpoint and training log disagree")
        check(f.stem == f"{i:04d}" and Path(r["ckpt"]).name == f.name and r["steps"] == m["env_steps"],
              "Missing or mismatched checkpoint")
        check(r["n"] == 2048 and r["scale"] == 0.5 and not r["sole_friction"], "Incorrect Holosoma protocol")
        # The timeout transition is counted (MAX_EPISODE + 1 in xsoma.evaluate).
        check(r["ended"] == 1 and 0 <= r["success"] <= 1 and 0 < r["len"] <= 1001,
              "Incomplete or invalid episode statistics")
        seconds = r["train_s"] if has_train_s else r["wall_s"] - startup
        curve.append(dict(iteration=m["it"], seconds=seconds, recorded_s=m["train_s"],
                          steps=int(m["env_steps"]), linear=r["rew_tracking_lin_vel"],
                          angular=r["rew_tracking_ang_vel"], err_v=r["err_v"], err_w=r["err_w"], success=r["success"]))
    check(curve[-1]["iteration"] == log[-1]["it"], "Missing last policy")
    scores = held(curve, lambda r: r["linear"] >= 0.95 and r["angular"] >= 0.8)
    return dict(**scores, env_steps=int(log[-1]["env_steps"]), episodes_per_checkpoint=2048, episode_seconds=20,
                prime=cfg.get("prime", 0), pre_runtime_s=log[-1].get("pre_runtime_s", 0),
                train_s=log[-1]["train_s"], iterations=log[-1]["it"],
                train_envs=cfg["num_envs"], budget_minutes=cfg["minutes"], checkpoint_minutes=cfg["ckpt_minutes"],
                startup_s=startup, curve=curve,
                **({"protocol": control} if control else {})), path, files


def torch_layout(method, saved, replicas=4):
    """Expected checkpoint partition in the release's fine/reproduction script."""
    parts = [(saved, 8 if replicas == 1 else 26)]
    if method == "blinkmimic":
        parts = [([n for n in saved if n < 1000], 9), ([n for n in saved if n >= 1000], 26)]
    groups = [part[i:i + size] for part, size in parts for i in range(0, len(part), size)]
    return {n: g for g in groups for n in g}


def release_schedule(clock, minutes, iterations, interval, period=0):
    """Reconstruct iteration, time (if enabled) and final saves from raw timestamps."""
    check(bool(clock) and len(clock) <= iterations and
          (clock[-1] >= minutes * 60 and (len(clock) == 1 or clock[-2] < minutes * 60)
           if minutes else len(clock) == iterations), "Incomplete or exceeded training budget")
    prev, next_timed = 0, period
    saved = []
    for it, seconds in enumerate(clock, 1):
        check(math.isfinite(seconds) and seconds > prev, "Invalid training clock")
        timed = period > 0 and seconds >= next_timed
        if it % interval == 0 or timed or it == len(clock):
            saved.append(it)
        if timed:
            next_timed += period
        prev = seconds
    return saved


def validate_torch_point(raw, row, group, replicas):
    """Check one release JSON against its CSV and the intended batch of worlds."""
    layout = raw["layout"]
    reps = [raw] if replicas == 1 else raw["reps"]
    motion = layout["motion"]
    names = motion["names"]
    check(motion["clips"] == len(names) == len(set(names)) == 40 and motion["frames"] == 441140
          and layout["reps"] == len(reps) == replicas, "Expected every clip in each replica")
    check(layout["group"] == group and layout["n_worlds"] == len(group) * replicas * 40,
          "Incorrect evaluation group")
    score, failures = float(row["norm_return"]), float(row["n_failed"])
    check(round(raw["norm_return"], 6) == score and raw["n_failed"] == failures, "Inconsistent score")
    failed = [clip for rep in reps for clip in rep["failed"]]
    csv_failed = row["failed"].split("|") if row["failed"] else []
    check(set(raw["per_clip"]) == set(names) and all(math.isfinite(v) for v in raw["per_clip"].values())
          and all(rep["n_failed"] == len(rep["failed"]) == len(set(rep["failed"])) for rep in reps)
          and sorted(raw["failed"]) == sorted(set(failed)) == sorted(csv_failed) and set(failed) <= set(names)
          and len(failed) == replicas * failures
          and sum(rep["norm_return"] for rep in reps) / replicas == raw["norm_return"],
          "Inconsistent per-clip or per-replica statistics")


def tracking(run, method):
    torch = method in {"instanttrack", "blinkmimic"}
    launch = read(run / "launch.json")
    main = method == "instanttrack" and launch.get("protocol") == "main"
    # Earlier trials precompiled 50-step chunks before starting the clock.
    protocol = launch.get("protocol", "aot") if torch else None
    direct = protocol in ("main", "fine")
    replicas = 1 if main else 4
    suffix = "" if main else "_r4"
    path = run / f"torch/eval{suffix}.csv" if torch else run / "eval_jax_r4.csv"
    files = sorted(run.glob("ckpt_*.npz"))
    saved = [int(p.stem.split("_")[-1]) for p in files]
    cfg = read(run / "args.json")
    check(cfg["ckpt_every"] == (2000 if main else 100), "Wrong checkpoint interval")
    check(cfg["seed"] == launch["seed"] and cfg["layout"] == "1GPU"
          and cfg["num_envs"] == 4096 and cfg["horizon"] == 32 and cfg["wm_batches"] == 5
          and cfg["hist"] == cfg["goal_frames"] == 10, "Wrong tracking recipe")
    check(cfg["learner"] == ("reference" if method == "blinkmimic" else "fast"), "Wrong tracking learner")
    if torch:
        check(cfg["njmax"] == 500, "Expected the original training constraint budget")
    if method == "instanttrack":
        check(cfg["eprobe_active"] == 372 and cfg["eprobe_async"] == 10 and cfg["pi_anneal_len"] == 3000
              and cfg["pi_anneal_min"] == .1, "Wrong InstantTrack version")
    if method == "xmimic2":
        check(cfg["term_rot"] == 1.5 and cfg["physics"] == "nabla", "Wrong XMimic v2 training physics")
    log = csv_rows(run / "train_log.csv")
    check((direct or log) and all(float(row["nonfinite"]) == 0 for row in log), "Missing or nonfinite training update")
    logged = {int(r["iteration"]): float(r["wall_min"]) * 60 for r in log}
    limit = cfg["max_minutes"]
    extras = dict(protocol=protocol) if torch else {}
    compiler = read(run / "compile.json")
    if direct:
        check((main or protocol == "fine") and cfg["ckpt_minutes"] == (3 if main else 0)
              and cfg["log_every"] == 50 and cfg["clock"] == "after_replay_before_learner",
              "Wrong release clock or checkpoint schedule")
        clock = read(run / "clock.json")
        schedule = release_schedule(clock, limit, cfg["iterations"], cfg["ckpt_every"], cfg["ckpt_minutes"] * 60)
        check(schedule == saved, "Missing scheduled or final release checkpoint")
        check(compiler["included_in_training"] is True and 0 < compiler["compile_s"] <= clock[0]
              and 0 < compiler["warm_s"] < math.inf, "Compilation must be included after replay warmup")
        iterations, train_s = len(clock), clock[-1]
        log_grid = list(range(50, iterations + 1, 50))
        if iterations == cfg["iterations"] and iterations % 50:
            log_grid.append(iterations)
        check([int(r["iteration"]) for r in log] == log_grid and
              all(math.isclose(clock[i-1], t, rel_tol=1e-5, abs_tol=.005) for i, t in logged.items()),
              "Missing or mistimed release training record")
        logged = {i: clock[i-1] for i in saved}
        extras.update(checkpoint_minutes=cfg["ckpt_minutes"], clock_sha256=digest(run / "clock.json"),
                      includes_compile=True, first_update_s=clock[0], replay_warmup_s=compiler["warm_s"])
        if method == "instanttrack":
            # tools/make_report.py::its drops the first 2000 updates and the last two windows.
            steady = [float(r["it_per_s"]) for r in log if int(r["iteration"]) > 2000]
            if len(steady) > 4:
                extras["steady_iterations_per_s"] = mean(steady[:-2])
    else:
        check(protocol in (None, "aot") and "clock" not in cfg, "Unknown training clock")
        iterations = int(log[-1]["iteration"])
        train_s = float(log[-1]["wall_min"]) * 60
        check(iterations >= cfg["iterations"] or (limit > 0 and train_s >= limit * 60 - 0.001),
              "Incomplete training budget")
        check([n for n in saved if n % 100 == 0] == list(range(100, iterations+1, 100)), "Missing scheduled checkpoint")
    rows = sorted(csv_rows(path), key=lambda r: int(r["iteration"]))
    check([int(r["iteration"]) for r in rows] == saved, "Incomplete or duplicate evaluation")
    groups = torch_layout(method, saved, replicas) if torch else {}
    curve = []
    for p, r in zip(files, rows, strict=True):
        score, failures = float(r["norm_return"]), float(r["n_failed"])
        seconds = float(r["train_wall_h"]) * 3600
        check(math.isclose(logged[int(r["iteration"])], seconds, rel_tol=1e-5, abs_tol=.005),
              "Checkpoint and training clock disagree")
        check(0 <= failures <= 40 and (replicas * failures).is_integer(), "Invalid failure count")
        check(bool(r["failed"]) == (failures > 0), "Failure count and names disagree")
        if torch:
            raw = read(run / "torch" / (p.stem + "_eval" + suffix + ".json"))
            validate_torch_point(raw, r, groups[int(r["iteration"])], replicas)
        curve.append(dict(iteration=int(r["iteration"]), seconds=seconds, score=score, failures=failures))
    def strict(r):
        return r["score"] >= 0.82 and r["failures"] == 0

    spacing = None if main else 100
    scores = held(curve, strict, spacing=spacing)
    held_six = held(curve, strict, spacing=spacing, count=6)["held_from"]
    first = next((r for r in curve if r["score"] >= 0.82), None)
    return dict(**scores, first_return=first, held_six=held_six, iterations=iterations, train_s=train_s,
                train_envs=cfg["num_envs"], budget_minutes=limit or None, budget_iterations=cfg["iterations"],
                training_njmax=cfg["njmax"] if method != "xmimic2" else None,
                clips=40, replicas=replicas, compile_s=compiler["compile_s"], curve=curve,
                **extras), path, files


def nabla(run):
    import tomllib
    from nablapo.eval.runner import light_checkpoints, plan_v1, load_protocol

    path = run / "eval_lafan1_nominal_origin.json"
    data = read(path)
    protocol = data["protocol"]
    check(len(set(data["clips"])) == len(data["clips"]) == 40
          and protocol == load_protocol("lafan1_nominal_origin"), "Wrong NablaMimic evaluator")
    check(not (run / "DIVERGED").exists(), "NablaMimic diverged")
    config = tomllib.loads((run / "config.resolved.toml").read_text())
    budget = config["run"]["updates"]
    check(int((run / "DONE").read_text()) == budget, "NablaMimic did not finish its budget")
    check(config["run"]["seed"] == read(run / "launch.json")["seed"]
          and config["task"]["physics"] == "engine" and config["task"]["ref_vel_point"] == "origin"
          and config["learner"]["num_envs"] == 2048 and config["learner"]["window"]["horizon"] == 64,
          "Unexpected NablaMimic training configuration")
    files = dict(light_checkpoints(run))
    rows = sorted(data["results"].values(), key=lambda r: r["update"])
    check([r["update"] for r in rows] == plan_v1(run) and rows[-1]["update"] == budget,
          "Incomplete NablaMimic run or checkpoint coverage")
    for r in rows:
        check(r["provenance"]["checkpoint_sha256"] == digest(files[r["update"]])
              and r["provenance"]["config_sha256"] == digest(run / "config.resolved.toml")
              and r["provenance"]["protocol_sha256"] == protocol["sha256"]
              and r["fall_cause_counts"]["nonfinite"] == 0
              and 0 <= r["failed_clips"] <= 40, "Mismatched evaluation provenance")
    curve = [dict(iteration=r["update"], seconds=r["wall_s"], score=r["full_norm_return"],
                  failures=r["failed_clips"]) for r in rows]
    validate_curve(curve)
    levels = {str(t): next((r for r in curve if r["score"] >= t), None) for t in (0.721, 0.866, 0.890, 0.938)}
    zero = next((r for r in curve if r["failures"] == 0), None)
    return dict(levels=levels, first_zero=zero, last=curve[-1], clips=40, curve=curve, train_envs=2048,
                train_s=curve[-1]["seconds"], iterations=budget,
                budget_iterations=budget), path, [files[r["update"]] for r in rows]


def summarize(run):
    launch, audit = read(run / "launch.json"), read(run / "lux.json")
    method = launch["method"]
    validate_lux(method, audit)
    if method.startswith("xsoma"):
        metrics, path, files = xsoma(run)
    elif method == "nablamimic":
        metrics, path, files = nabla(run)
    else:
        metrics, path, files = tracking(run, method)
    summary = dict(method=method, seed=launch["seed"], checkpoints=len(metrics["curve"]), backend=audit["backend"],
                   device=launch.get("device", audit["devices"][0]), export_sha256=audit["kernels"]["source"],
                   recipe_sha256=recipe_digest(run, method), lux_sha256=digest(run / "lux.json"),
                   upstream={r["name"]: r["commit"] for r in launch.get("upstream", [])},
                   wall_seconds_including_compile=audit["wall_seconds_including_compile"],
                   versions=audit["kernels"]["versions"], jax=audit["jax"], lowerings=audit["lowerings"],
                   networks=audit["networks"], evaluation_sha256=digest(path), **metrics)
    if files:
        summary["last_weights_sha256"] = digest(files[-1])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    for run in args.runs:
        out = summarize(run)
        (run / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        print(run.name, json.dumps({k: v for k, v in out.items() if k not in {"curve", "networks", "lowerings"}}))
