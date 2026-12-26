"""Independent test poses, rewards and resets from the upstream Pymunk environment."""
from pathlib import Path
import json
import numpy as np
from diffusion_policy.env.pusht.pusht_env import PushTEnv, pymunk_to_shapely

poses = [(256, 256, np.pi/4), (250, 257, .75), (257, 256, np.pi/4), (150, 75, 1.4),
         (225, 266, 2.6), (330, 193, -1.2), (256, 256, 3*np.pi/4), (233, 208, 36.1)]
env = PushTEnv(legacy=True)
seeds = []
for seed in [0, 1, 2, 20, 205, *range(100000, 100050)]:
    env.seed(seed)
    env.reset()
    info = env._get_info()
    seeds.append(dict(seed=seed, pose=list(info["pos_agent"]) + list(info["block_pose"])))
goal = pymunk_to_shapely(env._get_goal_pose_body(env.goal_pose), env.block.shapes)
areas = []
for pose in poses:
    block = pymunk_to_shapely(env._get_goal_pose_body(np.array(pose)), env.block.shapes)
    areas.append(dict(pose=pose, coverage=goal.intersection(block).area / goal.area))
path = Path(__file__).resolve().parents[1] / "runs" / "geometry.json"
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps(dict(resets=seeds, areas=areas), allow_nan=False) + "\n")
