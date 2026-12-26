"""Independent closed-loop and fixed-input checks using LeRobot and gym-aloha."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

from gym_aloha.env import AlohaEnv
import numpy as np
from safetensors.torch import load_file
import torch

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def upstream():
    # Load only the ACT modules and their torch imports. Avoid importing the rest
    # of LeRobot (training CLI, datasets, Hub and robot drivers).
    source = (ASSETS / "modeling_act.py").read_bytes()
    if sha256(source).hexdigest() != "10b35c63d56e51f917ae9c7c31b3f52e5f60b6e9bb97df3e80f683f12727932c":
        raise ValueError("Expected LeRobot revision 3c0a209")
    source = source.decode()
    body = source[:source.index("from lerobot.")] + source[source.index("class ACTTemporalEnsembler:"):]
    scope = {"ACTConfig": SimpleNamespace}
    exec(compile(body, "modeling_act.py", "exec"), scope)
    return scope


def load(name, cls):
    state = load_file(ASSETS / f"{name}.safetensors")
    if name == "original":
        state["model.encoder_1d_feature_pos_embed.weight"] = state.pop(
            "model.encoder_robot_and_latent_pos_embed.weight"
        )
        stats = {}
        for prefix, key in [("normalize_inputs.buffer_observation_images_top", "observation.images.top"),
                            ("normalize_inputs.buffer_observation_state", "observation.state"),
                            ("unnormalize_outputs.buffer_action", "action")]:
            for suffix in (".mean", ".std"):
                stats[key + suffix] = state[prefix + suffix]
    else:
        stats = load_file(ASSETS / "stats.safetensors")
    vec = SimpleNamespace(shape=(14,))
    cfg = SimpleNamespace(
        use_vae=True, latent_dim=32, dim_model=512, n_heads=8, n_encoder_layers=4, n_decoder_layers=1,
        n_vae_encoder_layers=4, pre_norm=False, chunk_size=100, robot_state_feature=vec, action_feature=vec,
        image_features={"top": True}, env_state_feature=None, vision_backbone="resnet18",
        replace_final_stride_with_dilation=False, pretrained_backbone_weights=None,
        dim_feedforward=3200, dropout=0.1, feedforward_activation="relu"
    )
    model = cls(cfg)
    model.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("model.")}, strict=True)
    return model.eval(), stats


def batch(rgb, state, stats):
    def norm(x, key):
        return (x - stats[key + ".mean"]) / (stats[key + ".std"] + 1e-8)
    image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div(255).contiguous()
    return {"observation.images": norm(image, "observation.images.top")[None, None],
            "observation.state": norm(torch.tensor(state, dtype=torch.float32), "observation.state")[None]}


def objective(model, x, target):
    # A deterministic partial chunk with 17 padded targets.
    mask = torch.arange(100)[None] >= 83
    x = dict(x, action=target, action_is_pad=mask)
    torch.manual_seed(17)
    eps = torch.randn(32)
    torch.manual_seed(17)
    out, (mu, logvar) = model(x)
    l1 = ((target - out).abs() * ~mask[..., None]).mean()
    kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum()
    return dict(eps=eps.tolist(), mu=mu[0].tolist(), logvar=logvar[0].tolist(),
                l1=l1.item(), kl=kl.item(), total=(l1 + 10 * kl).item())


@torch.inference_mode()
def evaluate(name, env, model, stats, seeds, out):
    physics = env._env.physics
    rows = []
    for seed in seeds:
        save = seed == 1001
        obs, _ = env.reset(seed=seed)
        rewards, frames, qpos, chunks = [], [], [physics.data.qpos.tolist()], []
        for step in range(300):
            if step % 100 == 0:
                rgb = physics.render(height=480, width=640, camera_id="top")
                x = batch(rgb, obs["agent_pos"], stats)
                prediction = model(x)[0]
                actions = (prediction[0] * stats["action.std"] + stats["action.mean"]).numpy()
                if save:
                    frames.append(rgb.tobytes())
                    chunks.append(dict(state=obs["agent_pos"].tolist(), actions=actions.tolist()))
                    if step == 0:
                        chunks[-1]["objective"] = objective(model, x, prediction)
            obs, reward, done, _, _ = env.step(actions[step % 100])
            rewards.append(reward)
            if save:
                qpos.append(physics.data.qpos.tolist())
            if done:
                break
        rows.append(dict(seed=seed, steps=len(rewards), peak=max(rewards), total=sum(rewards), success=done))
        if save:
            with ZipFile(out / f"{name}.zip", "w", ZIP_DEFLATED) as z:
                for i, frame in enumerate(frames):
                    z.writestr(f"{i}.rgb", frame)
                z.writestr("trace.json", json.dumps(dict(chunks=chunks, poses=qpos, rewards=rewards)))
        if len(rows) % 10 == 0 or len(rows) <= 3 or seed == seeds[-1]:
            print(name, len(rows), sum(r["success"] for r in rows), rows[-1], flush=True)
            (out / f"{name}.json").write_text(json.dumps(rows, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--start", type=int, default=1000)
    parser.add_argument("--model", choices=["lerobot", "original", "both"], default="both")
    parser.add_argument("--out", type=Path, default=Path("runs/python"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cls = upstream()["ACT"]
    env = AlohaEnv(task="transfer_cube", obs_type="pixels_agent_pos")
    # Gym renders three views at every step. Only top at chunk boundaries is consumed.
    # Keep reset, step, contact rewards and all dynamics in upstream gym-aloha.
    task = env._env.task
    task.get_observation = lambda p: {"qpos": task.get_qpos(p), "images": {"top": np.empty(0)}}
    for name in (["lerobot", "original"] if args.model == "both" else [args.model]):
        evaluate(name, env, *load(name, cls), range(args.start, args.start + args.count), args.out)


if __name__ == "__main__":
    main()
