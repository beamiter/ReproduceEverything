"""Write two training clips and one validation clip for the mjlab G1 smoke run."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

FPS = 60


def reference(names, steps, arms):
    # A fixed pelvis and smooth arm motion. Targets are prescribed poses.
    # Only the policy rollout runs the physics simulator.
    q = np.zeros((steps + 1, len(names)))
    dq = np.zeros_like(q)
    for side, sign in (("left", 1), ("right", -1)):
        for part, angle in (("hip_pitch", -0.312), ("knee", 0.669),
                            ("ankle_pitch", -0.363), ("elbow", 0.6),
                            ("shoulder_pitch", 0.2), ("shoulder_roll", sign * 0.2)):
            q[:, names.index(f"{side}_{part}_joint")] = angle
    phase = np.linspace(0, 2 * np.pi, steps + 1)
    for side in arms:
        for part, amplitude in (("shoulder_pitch", -0.62), ("elbow", -0.35)):
            col = names.index(f"{side}_{part}_joint")
            q[:, col] += amplitude * (1 - np.cos(phase)) / 2
            dq[:, col] = amplitude * (np.pi * FPS / steps) * np.sin(phase)
    root = np.zeros((steps + 1, 3))
    root[:, 2] = 0.758
    return dict(fps=FPS, joint_names=names, joint_pos=q, joint_vel=dq, root_pos_w=root,
                root_quat_w=np.tile([1., 0., 0., 0.], (steps + 1, 1)),
                root_lin_vel_w=np.zeros_like(root), root_ang_vel_w=np.zeros_like(root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--long-tests", action="store_true",
                        help="also generate three slower held-out motions for policy refinement")
    args = parser.parse_args()
    names = [joint.attrib["name"] for joint in ET.parse(args.xml).iterfind("worldbody//joint")]
    if len(set(names)) != 29 or len(names) != 29:
        parser.error("expected the 29 named hinge joints of mjlab G1")
    args.output.mkdir(parents=True)
    clips = [("left", 45, ("left",)), ("right", 105, ("right",)),
             ("both", 75, ("left", "right"))]
    if args.long_tests:
        clips.extend([("left_slow", 120, ("left",)), ("right_slow", 150, ("right",)),
                      ("both_slow", 180, ("left", "right"))])
    for name, steps, arms in clips:
        np.savez(args.output / f"{name}.npz", **reference(names, steps, arms))


if __name__ == "__main__":
    main()
