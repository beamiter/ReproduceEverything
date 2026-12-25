"""Audit a directory of small G1 runs, without loading any serialized policies."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

TRACKERS = ("instanttrack", "blinkmimic", "xmimic", "nablamimic")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_hash(path):
    require(path.is_file() and path.stat().st_size > 0, f"missing or empty checkpoint: {path}")
    return sha(path)


def finite(data):
    if isinstance(data, list):
        return all(map(finite, data))
    if isinstance(data, dict):
        return all(map(finite, data.values()))
    return not isinstance(data, float) or math.isfinite(data)


def number(x):
    try:
        return type(x) in (int, float) and math.isfinite(x)
    except OverflowError:
        return False


def audit_profile(profile):
    """Check the five-command XSoma CLI schedule and step-weighted errors."""
    schedule = ((50, [0, 0, 0]), (150, [0.4, 0, 0]), (100, [0.1, 0, 0.5]),
                (100, [0, -0.25, -0.5]), (100, [0, 0, 0]))
    metrics = ("mean_velocity_error", "mean_yaw_rate_error")

    def matches(values, target):
        return isinstance(values, list) and len(values) == len(target) and all(
            number(x) and math.isclose(x, y, rel_tol=1e-6) for x, y in zip(values, target))

    def counts(row, target):
        require(isinstance(row, dict) and type(row.get("requested")) is int and
                row["requested"] == target and type(row.get("steps")) is int and
                0 <= row["steps"] <= target, "invalid XSoma profile step count")
        for key in metrics:
            require(key in row and ((number(row[key]) and row[key] >= 0)
                    if row["steps"] else row[key] is None), f"invalid profile {key}")
        return row["steps"]

    require(isinstance(profile, dict) and profile.get("reload_matches") is True,
            "XSoma command profile did not reproduce on reload")
    for label in ("before", "after"):
        trial = profile.get(label)
        n = counts(trial, sum(length for length, _ in schedule))
        segments = trial.get("segments")
        require(isinstance(segments, list) and len(segments) == len(schedule) and
                matches(trial.get("origin"), [0, 0]), "missing XSoma command profile or wrong origin")
        status = "completed"
        for row, (length, command) in zip(segments, schedule):
            steps = counts(row, length)
            require(matches(row.get("velocity"), command), "unexpected XSoma profile command")
            if status != "completed":
                require(row.get("status") == "unreached" and steps == 0,
                        "XSoma profile continued after termination")
                continue
            status = row.get("status")
            require((status == "completed" and steps == length) or
                    (status == "fall" and steps > 0) or
                    (status == "unstable" and steps < length), "invalid XSoma segment termination")
        require(trial.get("status") == status and trial.get("failed") is (status != "completed") and
                sum(s["steps"] for s in segments) == n, "inconsistent XSoma profile outcome")
        if n:
            for key in metrics:
                mean = math.fsum(s["steps"] * s[key] for s in segments if s["steps"]) / n
                require(math.isclose(trial[key], mean, rel_tol=1e-8, abs_tol=1e-12),
                        f"incorrect step-weighted profile {key}")
    return profile


def float32(value):
    # JSON3 prints the shortest decimal that round-trips to Float32.
    # Recover those bits before taking the Float64 average used in Julia.
    return struct.unpack("f", struct.pack("f", value))[0]


def audit_trial(row, index):
    require(isinstance(row, dict) and type(row.get("clip")) is int and row["clip"] == index
            and type(row.get("start")) is int and row["start"] == 1, "invalid evaluation start")
    require(type(row.get("failed")) is bool and type(row.get("requested")) is int
            and type(row.get("steps")) is int and row["requested"] > 0
            and 0 <= row["steps"] <= row["requested"], "invalid evaluation length")
    require(row["failed"] or row["steps"] == row["requested"], "silent truncation")
    require(number(row.get("normalized_return")), "invalid return")


def audit_score(candidate):
    rows = candidate.get("evaluations")
    require(isinstance(rows, list) and rows, "missing full-clip evaluations")
    for index, row in enumerate(rows, 1):
        audit_trial(row, index)
    returns = [float32(row["normalized_return"]) for row in rows]
    score = (sum(not r["failed"] for r in rows), math.fsum(returns) / len(rows),
             min(returns), math.fsum(r["steps"] / r["requested"] for r in rows) / len(rows))
    for key, value in zip(("completed", "mean_return", "worst_return", "mean_completion"), score):
        require(number(candidate.get(key)) and
                math.isclose(candidate[key], value, rel_tol=1e-6, abs_tol=1e-7),
                f"invalid evaluation {key}")
    return score


def audit_resets(report):
    """Recompute the training-only curriculum, independent of checkpoint selection."""
    cfg = report["curriculum"]
    clips, every, share = cfg["clips"], cfg["every"], cfg["uniform_share"]
    require(report.get("balance_clips") is True and cfg.get("source") == "training" and
            isinstance(clips, list) and len(clips) == len(report["before"]) > 0,
            "invalid training clip set")
    require(type(every) is int and every > 0 and type(share) in (int, float) and 0 < share <= 1,
            "invalid curriculum schedule")
    history = cfg["history"]
    require([r["iteration"] for r in history] == list(range(0, len(report["history"]), every))
            and history[0]["evaluations"] == report["before"], "invalid curriculum assessments")
    horizons = [r["requested"] for r in report["before"]]
    for assessment in history:
        rows = assessment["evaluations"]
        require([r["requested"] for r in rows] == horizons, "training horizons changed")
        difficulty = []
        for i, row in enumerate(rows, 1):
            audit_trial(row, i)
            difficulty.append(1 - min(1, max(0, float32(row["normalized_return"]))) + row["failed"])
        total = math.fsum(difficulty)
        expected = [share / len(clips) + (1 - share) * d / total if total else 1 / len(clips)
                    for d in difficulty]
        for key, values in (("difficulty", difficulty), ("probabilities", expected)):
            actual = assessment[key]
            require(len(actual) == len(clips) and all(
                type(a) in (int, float) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-14)
                for a, b in zip(actual, values)), f"invalid reset {key}")
    counts = [0] * len(clips)
    for row in report["history"]:
        c = row["collection"]
        resets = c["clip_resets"]
        require(len(resets) == len(clips) and all(type(n) is int and n >= 0 for n in resets)
                and sum(resets) == c["episodes"], "wrong reset counts")
        counts = [a + b for a, b in zip(counts, resets)]
    return dict(**cfg, total_resets=counts)


def audit_commands(report):
    """Check real time, resampling counts and the range of imagined switches."""
    cfg = report["curriculum"]
    hold, ramp = cfg["hold_steps"], cfg["ramp_steps"]
    require(all(type(x) is int and x > 0 for x in (hold, ramp)) and
            all(type(x) in (int, float) and 0 <= x <= 1
                for x in (cfg["initial_scale"], cfg["stand_probability"])), "invalid command schedule")
    elapsed, switches, falls = 0, 0, 0
    for info in [report["warmup"], *(row["info"] for row in report["history"])]:
        n = info["transitions"]
        require(type(n) is int and n > 0 and n % 2 == 0 and
                all(type(info[k]) is int and 0 <= info[k] <= n for k in ("standing", "switches", "falls")),
                "invalid command counts")
        ticks = n // 2  # The CLI uses two independent streams.
        elapsed += ticks
        falls += info["falls"]
        switches += info["switches"]
        scale = cfg["initial_scale"] + (1 - cfg["initial_scale"]) * min(1, elapsed / ramp)
        require(info["elapsed"] == elapsed and math.isclose(info["command_scale"], scale, abs_tol=1e-7),
                "incorrect command progression")
        if not falls and elapsed < 1000:
            require(switches == 2 * (elapsed // hold), "wrong number of command switches")
    batch = 4 if report["smoke"] else 64
    low, remainder = divmod(report["horizon"] - 1, hold)
    for row in report["history"]:
        for metric in row["update"]["metrics"]:
            count = metric["planned_switches"]
            require(type(count) is int and batch * low <= count <= batch * (low + bool(remainder)),
                    "invalid imagined switch count")
    return dict(**cfg, elapsed=elapsed, switches=switches)


def selection_key(score, rank):
    """Order recomputed full-clip scores, always giving priority to completions."""
    require(rank in ("mean", "worst"), "unknown checkpoint ranking")
    completed, mean, worst, completion = score
    return score if rank == "mean" else (completed, worst, mean, completion)


def audit_selection(selection, directory, iterations):
    """Recompute the ranking from full-clip rollouts, including iteration zero."""
    every = selection["every"]
    require(type(every) is int and every > 0, "invalid validation interval")
    require(selection["source"] in ("validation", "training"), "unknown validation source")
    require(selection["reload_matches"] is True, "best policy was not checked")
    clips = selection["clips"]
    require(isinstance(clips, list) and clips and all(isinstance(c, str) and c for c in clips),
            "missing validation clips")
    candidates = selection["candidates"]
    rank = selection.get("rank", "mean")
    schedule = [*range(0, iterations, every), iterations]
    require(all(type(c["iteration"]) is int for c in candidates) and
            [c["iteration"] for c in candidates] == schedule, "incomplete validation schedule")
    plan = None
    scores = []
    for candidate in candidates:
        rows = candidate["evaluations"]
        require(len(rows) == len(clips), "wrong validation clip count")
        horizons = [row["requested"] for row in rows]
        require(plan is None or horizons == plan, "validation horizons changed")
        plan = horizons
        scores.append(selection_key(audit_score(candidate), rank))
    best = max(range(len(scores)), key=scores.__getitem__)
    require(type(selection.get("best_iteration")) is int and schedule[best] == selection["best_iteration"],
            "incorrect winning checkpoint")
    result = dict(source=selection["source"], clips=clips, best_iteration=schedule[best],
                  checkpoint_sha256=checkpoint_hash(directory / "best.jls"), candidates=candidates)
    if "rank" in selection:
        result["rank"] = rank
    return result


def audit_native(report):
    """Validate the native MJCF and solver settings recorded by the G1 CLI."""
    require(report.get("engine") == "native" and report.get("gradient") == "discrete_adjoint",
            "expected native NablaMimic discrete adjoint")
    solver = report.get("solver")
    require(isinstance(solver, dict) and
            all(type(solver.get(k)) is int and solver[k] > 0
                for k in ("bodies", "joints", "points", "substeps", "iterations")) and
            solver["bodies"] == 30 and solver["joints"] == 29, "invalid G1 solver sizes")
    require(all(type(solver.get(k)) in (float, int) and math.isfinite(solver[k]) and solver[k] >= 0
                for k in ("friction", "erp", "cfm")) and solver["erp"] <= 1, "invalid contact parameters")
    return dict(engine=report["engine"], gradient=report["gradient"], solver=solver)


def audit_controller(report, require_balance=False):
    """Keep the legacy residual format distinct from the standing G1 head."""
    if "controller" not in report:
        require(not require_balance, "missing G1 balance controller")
        return {}
    require(report.get("name") == "nablamimic" and report["controller"] == "g1_balance",
            "unexpected tracking controller")
    return dict(controller=report["controller"])


def audit_nabla(report):
    """Check the action regression and the objective used for its gradient."""
    require(report.get("name") == "nablamimic", "expected NablaMimic")
    rows = report.get("history")
    require(isinstance(rows, list) and rows, "missing NablaMimic history")
    legacy = "nabla_update" not in report
    target = 0.02
    if not legacy:
        cfg = report["nabla_update"]
        require(isinstance(cfg, dict) and cfg.get("objective") in ("window", "bootstrap"),
                "invalid NablaMimic objective")
        require(type(cfg.get("seed")) is int and cfg["seed"] >= 0 and
                type(cfg.get("horizon")) is int and cfg["horizon"] > 0,
                "invalid NablaMimic seed or horizon")
        require(number(cfg.get("target_rms")) and cfg["target_rms"] > 0 and
                number(cfg.get("exploration")) and cfg["exploration"] >= 0 and
                number(cfg.get("gamma")) and 0 < cfg["gamma"] < 1,
                "invalid NablaMimic update settings")
        target = cfg["target_rms"]

    decay = 0 if legacy else cfg.get("policy_ema", 0)
    require(number(decay) and (decay == 0 or 0 < decay < 1 and 0 < float32(decay) < 1),
            "invalid NablaMimic policy EMA decay")
    require(("online" in report) == (decay > 0), "online comparison must accompany policy EMA")

    for row in rows:
        require(isinstance(row, dict) and number(row.get("gradient_rms")) and row["gradient_rms"] > 0
                and number(row.get("window_return")) and number(row.get("critic_loss"))
                and row["critic_loss"] >= 0, "invalid NablaMimic metrics")
        rms, losses = row.get("target_rms"), row.get("losses")
        # The first regression evaluates the unmodified network. Its MSE is
        # the squared displacement of the fixed targets, up to Float32 error.
        require(number(rms) and rms > 0 and math.isclose(rms, target, rel_tol=5e-5)
                and isinstance(losses, list) and len(losses) == 4
                and all(number(x) and x >= 0 for x in losses)
                and losses[0] > 0 and math.isclose(losses[0], float(rms) * rms, rel_tol=5e-5),
                "invalid gradient regression")
        if legacy:
            require("reward_return" not in row and "bootstrap_return" not in row,
                    "missing NablaMimic update settings")
            continue
        reward, bootstrap = row.get("reward_return"), row.get("bootstrap_return")
        require(number(reward) and number(bootstrap) and
                math.isclose(row["window_return"], float(reward) + bootstrap, rel_tol=1e-6, abs_tol=1e-7),
                "invalid NablaMimic return components")
        require(cfg["objective"] == "bootstrap" or bootstrap == 0,
                "unexpected bootstrap in window objective")
        if "samples" in row:
            # The smoke and pilot CLIs both draw four replay starts. Only
            # the finite-window objective drops samples past a clip end.
            full = 4 * cfg["horizon"]
            require(type(row["samples"]) is int and 4 <= row["samples"] <= full and
                    (cfg["objective"] == "window" or row["samples"] == full),
                    "invalid NablaMimic sample count")
    result = dict(last_losses=rows[-1]["losses"], target_rms=rows[-1]["target_rms"])
    if not legacy:
        result.update(nabla_update=cfg, window_return=rows[-1]["window_return"],
                      reward_return=rows[-1]["reward_return"], bootstrap_return=rows[-1]["bootstrap_return"])
    return result


def audit_online(report, directory):
    """Compare the online and averaged policies on the same full-clip schedule."""
    online = report["online"]
    require(isinstance(online, dict) and online.get("reload_matches") is True,
            "online policy was not checked on reload")

    def horizons(rows):
        require(isinstance(rows, list) and rows, "missing paired evaluations")
        for i, row in enumerate(rows, 1):
            audit_trial(row, i)
            require(row["normalized_return"] <= row["steps"] / row["requested"] + 1e-5,
                    "return exceeds the maximum for the executed steps")
        return [row["requested"] for row in rows]

    trials = online.get("evaluations")
    require(horizons(trials) == horizons(report["evaluations"]) == horizons(report["before"]),
            "online and averaged training horizons differ")
    selection = report.get("selection")
    paired = selection["candidates"] if selection else []
    candidates = online.get("candidates")
    require(isinstance(candidates, list) and len(candidates) == len(paired),
            "incomplete online validation schedule")
    for current, averaged in zip(candidates, paired):
        require(isinstance(current, dict) and type(current.get("iteration")) is int
                and current["iteration"] == averaged["iteration"], "wrong online validation iteration")
        require(horizons(current.get("evaluations")) == horizons(averaged["evaluations"]),
                "online and averaged validation horizons differ")
        audit_score(current)
        # The averaged policy starts from the same initialization and
        # copies the first actor update before applying the EMA recurrence.
        if current["iteration"] <= 1:
            require(current["evaluations"] == averaged["evaluations"], "initial policies disagree")
    if selection and selection["source"] == "training":
        require(candidates[0]["evaluations"] == report["before"] and
                candidates[-1]["evaluations"] == trials and
                paired[-1]["evaluations"] == report["evaluations"], "training evaluations disagree")
    return dict(checkpoint_sha256=checkpoint_hash(directory / "online.jls"), reload_matches=True,
                evaluations=trials, candidates=candidates)


def audit_snapshots(report, directory):
    """Check all intermediate checkpoints. Final policies live in the run directory."""
    cfg = report["snapshots"]
    require(isinstance(cfg, dict) and type(cfg.get("every")) is int and cfg["every"] > 0,
            "invalid snapshot interval")
    iterations = cfg.get("iterations")
    require(isinstance(iterations, list) and all(type(i) is int for i in iterations)
            and iterations == list(range(cfg["every"], len(report["history"]), cfg["every"])),
            "incorrect snapshot schedule")
    checkpoints = []
    for i in iterations:
        folder = directory / "snapshots" / str(i)
        entry = dict(iteration=i, checkpoint_sha256=checkpoint_hash(folder / "policy.jls"))
        if "online" in report:
            entry["online_sha256"] = checkpoint_hash(folder / "online.jls")
        checkpoints.append(entry)
    return dict(every=cfg["every"], iterations=iterations, checkpoints=checkpoints)


def audit(root, name, *, require_balance=False):
    directory = root / name
    report = directory / "report.json"
    checkpoint = directory / "policy.jls"
    r = json.loads(report.read_text())
    require(finite(r), f"{name} non-finite metric")
    require(name == "nablamimic" or not any(k in r for k in ("nabla_update", "online", "snapshots")),
            "unexpected NablaMimic update settings")
    require((r["smoke"] or r.get("pilot")) and r["reload_matches"] and checkpoint.stat().st_size > 0,
            f"{name} missing reload check or policy")
    rows = r["history"]
    n = len(rows)
    require(n >= 3, f"{name} needs at least three iterations")
    require(len(r["prefix"]) == len(r["evaluations"]) == len(r["before"]) > 0, "missing evaluations")
    for trial in r["before"] + r["prefix"] + r["evaluations"]:
        require(0 < trial["steps"] <= trial["requested"], "invalid length")
        require(trial["failed"] or trial["steps"] == trial["requested"], "silent truncation")
    for trial in r["prefix"]:
        require(not trial["failed"] and trial["steps"] == (50 if name == "xsoma" else 25),
                f"{name} failed short evaluation")
    result = dict(size="smoke" if r["smoke"] else "pilot",
                  iterations=n, updates=r["updates"], world_updates=r["world_updates"],
                  reload_matches=True, report_sha256=sha(report), checkpoint_sha256=sha(checkpoint),
                  before=r["before"], prefix=r["prefix"], evaluations=r["evaluations"])
    result.update(audit_controller(r, require_balance))
    if name == "xsoma":
        if "command_profile" in r:
            result["command_profile"] = audit_profile(r["command_profile"])
        require(r["tiles"] > 0 and r["horizon"] == 48 and r["updates"] == 2*n and
                r["world_updates"] == n, "wrong XSoma setup")
        require(len(r["evaluations"]) == 3, "missing velocity commands")
        for row in rows:
            info = row["info"]
            require(info["noisy"] == info["deterministic"] > 0, "incorrect exploration split")
            require(len(row["update"]["metrics"]) == 2 and
                    all(g["actor_grad_norm"] > 0 for g in row["update"]["metrics"]), "invalid gradient")
        if "curriculum" in r:
            result["curriculum"] = audit_commands(r)
        result.update(horizon=r["horizon"], tiles=r["tiles"])
    else:
        require(r["updates"] == n and r["name"] == name and r["fps"] == 60, "wrong tracking setup")
        if r.get("selection") is not None:
            result["selection"] = audit_selection(r["selection"], directory, n)
        if "balance_clips" in r:
            require(type(r["balance_clips"]) is bool, "invalid reset mode")
            result["balance_clips"] = r["balance_clips"]
        if "curriculum" in r:
            result["curriculum"] = audit_resets(r)
        require(all(row["collection"]["transitions"] > 0 for row in rows), "no transitions")
        if name == "nablamimic":
            require(r["world_updates"] == 0, "unexpected model training")
            if any(k in r for k in ("engine", "gradient", "solver")):
                result.update(audit_native(r))
            result.update(audit_nabla(r))
            if "online" in r:
                result["online"] = audit_online(r, directory)
            if "snapshots" in r:
                result["snapshots"] = audit_snapshots(r, directory)
        else:
            require(r["world_updates"] == (n if r["smoke"] else 3*n) and
                    all(row["update"]["actor_grad_norm"] > 0 for row in rows),
                    "invalid tracking update")
            parallel = sum(row["parallel"] for row in rows)
            require(parallel == (n if name == "xmimic" else 0), "unexpected scheduling")
            if name == "xmimic":
                require(r["threads"] >= 3, "parallel test requires at least three threads")
            probes = [row["probe"] for row in rows if row["probe"]]
            rates = [row["update"]["actor_rate"] for row in rows]
            if name == "instanttrack":
                require(not probes and len(set(rates)) == 1, "unexpected curriculum")
            else:
                require(probes and 0 < r["decay_at"] <= (1 if r["smoke"] else 200)
                        and rates[0] > rates[-1] and rates == sorted(rates, reverse=True), "missing curriculum")
            result.update(parallel_iterations=parallel, rate_start=rates[0], rate_end=rates[-1],
                          decay_at=r["decay_at"], probe_sweeps=len(probes),
                          probe_failures=sum(p["failures"] for p in probes))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("xml", type=Path)
    p.add_argument("motion", type=Path)
    p.add_argument("--extra-motion", type=Path, action="append", default=[],
                   help="additional training or validation file to include in the input hashes")
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--tracking-only", action="store_true", help="only check the three world-model trackers")
    subset.add_argument("--native-only", action="store_true", help="require and check only native NablaMimic")
    p.add_argument("--g1-balance", action="store_true", help="require and check only G1 feedback NablaMimic")
    args = p.parse_args()
    if args.tracking_only and args.g1_balance:
        p.error("--g1-balance requires NablaMimic and cannot be combined with --tracking-only")
    names = TRACKERS[:3] if args.tracking_only else (*TRACKERS, "xsoma")
    if args.native_only or args.g1_balance:
        names = ("nablamimic",)
    runs = {name: audit(args.root, name, require_balance=args.g1_balance) for name in names}
    if args.native_only:
        require(runs["nablamimic"].get("engine") == "native", "missing native engine report")
    summary = dict(xml_sha256=sha(args.xml), motion_sha256=sha(args.motion), runs=runs)
    if args.extra_motion:
        summary["extra_motions"] = [dict(name=f.name, sha256=sha(f)) for f in args.extra_motion]
    print(json.dumps(summary, allow_nan=False, indent=2))
