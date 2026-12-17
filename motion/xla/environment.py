"""Identify the runtime that executes each part of the release protocol."""
from importlib import metadata, util
import os
from pathlib import Path
import platform
import subprocess
import sys


def launch_load():
    """Snapshot the single-card host before importing the trainer or evaluator.

    This is diagnostic metadata. Never claim exclusive use from one sample.
    Do not record other processes' identities.
    """
    def query(fields):
        return subprocess.check_output(["nvidia-smi", "--query-" + fields, "--format=csv,noheader,nounits"],
                                       text=True, stderr=subprocess.DEVNULL, timeout=5).strip().splitlines()
    data = {}
    if hasattr(os, "sched_getaffinity"):
        data["cpu_count"] = len(os.sched_getaffinity(0))
    try:
        cards = query("gpu=memory.used,utilization.gpu")
        if len(cards) == 1:
            used, utilization = map(int, cards[0].split(","))
            allocations = list(map(int, query("compute-apps=used_gpu_memory")))
            data.update(gpu_used_mib=used, gpu_utilization_pct=utilization,
                        compute_processes=len(allocations), compute_mib=sum(allocations))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass  # A GPU can still run XLA without nvidia-smi or NVML access.
    return data


def check_warp(root, env):
    from nablapo.cli.setup_warp import expected_hash, tree_hash
    local = root / "warp-adjoint"
    if local.is_dir():
        sys.path.insert(0, str(local))
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(local), env.get("PYTHONPATH"))))
    spec = util.find_spec("mujoco_warp")
    if spec is None:
        raise RuntimeError("Run nablapo-setup-warp before using NablaMimic")
    got = tree_hash(Path(spec.origin).parent.parent)
    if got != expected_hash():
        raise ValueError("The compiled learner requires the pinned MuJoCo Warp adjoint sources")
    return got


def runtime(root, method, evaluation, env):
    device = {"python": platform.python_version(), "launch_load": launch_load()}
    if evaluation and method in ("blinkmimic", "instanttrack"):
        expected = {"torch": "2.9.0+cu128", "mujoco": "3.11.0", "mujoco-warp": "3.11.0",
                    "warp-lang": "1.16.0", "mjlab": "1.6.0"}
    elif method == "nablamimic":
        expected = {"nablapo": "0.1.0", "nablaengine": "1.0.5", "jax": "0.12.0.1", "jaxlib": "0.12.0.1",
                    "mujoco": "3.17.0", "mujoco-mjx": "3.17.0", "warp-lang": "1.18.0+cu12"}
        device["warp_source_sha256"] = check_warp(root, env)
    else:
        expected = {"jax": "0.7.2", "jaxlib": "0.7.2", "mujoco": "3.17.0", "mujoco-mjx": "3.17.0",
                    "mujoco-warp": "3.17.0", "warp-lang": "1.19.0"}
        if not evaluation and method in ("xmimic2", "xsoma2"):
            expected["nablaengine"] = "1.0.5"
            env.setdefault("DK_ENGINE", "forest")
    for name, required in expected.items():
        actual = metadata.version(name)
        if actual != required and not (name == "warp-lang" and actual == required + "+cu12"):
            raise ValueError(f"Expected {name}=={required}, found {actual}")
        device[name] = actual
    return device
