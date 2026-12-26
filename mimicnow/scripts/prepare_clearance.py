#!/usr/bin/env python3
"""Export the two official gap networks with PyTorch for comparison with the Julia reader.

Usage: python prepare_clearance.py /path/to/MimicNow clearance.npz
Requires torch and numpy. Neither package is needed for direct .pt inference in Julia.
"""

import argparse
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch


DIGESTS = {
    "leg": "84d78c5c14b053a59f7680de97bd5c6fe6f0e476216e9f218cd659ec96287a9e",
    "body": "5280aa93a64006b521818bf51ebdcd4b1864945537d0d88f99e647d936cf9b42",
}


def keep_pairs(checkpoint):
    """Mask from self_collision.Admissibility(..., skip_leg_pairs=True)."""
    def leg(name):
        return any(key in name for key in ("hip", "knee", "ankle"))

    def side(name):
        return "left" if "left" in name else "right" if "right" in name else ""

    return np.array([
        i for i, (a, b) in enumerate(checkpoint["pair_names"])
        if i not in checkpoint["structural"] and not (leg(a) and leg(b) and side(a) != side(b))
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.upstream / "data" / "g1_description"
    xml = ET.parse(source / "g1_29dof.xml")
    limits = [joint.attrib["range"].split() for joint in xml.iter("joint") if "range" in joint.attrib]
    arrays = {"leg_hi": np.asarray(limits, dtype=np.float32)[:12, 1]}
    for name, digest in DIGESTS.items():
        path = source / f"{name}_gap_net.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unrecognized gap checkpoint: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint["state"]
        if name == "body":
            indices = keep_pairs(checkpoint)
            print(f"Keeping {len(indices)} of {checkpoint['n_pairs']} body outputs")
        for key in ("lo", "span"):
            arrays[f"{name}_{key}"] = state[key].numpy()
        for i in range(4):
            for key in ("weight", "bias"):
                value = state[f"net.{2*i}.{key}"].numpy()
                if i == 3 and name == "body":
                    value = value[indices]
                arrays[f"{name}_{key}{i}"] = value
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays)


if __name__ == "__main__":
    main()
