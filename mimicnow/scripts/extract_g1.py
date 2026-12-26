"""Extract the moving link parameters consumed by Julia FK and pin raw simulator assets."""
from pathlib import Path
import argparse
import hashlib
import xml.etree.ElementTree as ET

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("upstream", type=Path)
args = parser.parse_args()
out = Path(__file__).resolve().parents[1] / "data"
g1 = args.upstream / "data/g1_description"
xml = g1 / "g1_29dof.xml"
root = ET.parse(xml).getroot()
assets = [xml, g1/"LICENSE", g1/"leg_gap_net.pt", g1/"body_gap_net.pt"]
assets.extend(g1 / x.attrib["file"] for x in root.findall("asset/mesh"))
with (out/"assets.sha256").open("w") as fp:
    for f in sorted(assets):
        print(hashlib.sha256(f.read_bytes()).hexdigest(), f.relative_to(g1), file=fp)

ids = {"pelvis": 1}
with (out/"links.txt").open("w") as fp:
    print("# joint parent dx dy dz qw qx qy qz ax ay az lo hi", file=fp)
    parents = {b: p for p in root.iter("body") for b in p.findall("body")}
    for b in root.iter("body"):
        joint = b.find("joint")
        if joint is None:
            continue
        ids[b.attrib["name"]] = len(ids)+1
        print(joint.attrib["name"], ids[parents[b].attrib["name"]], b.get("pos", "0 0 0"),
              b.get("quat", "1 0 0 0"), joint.get("axis", "0 0 1"), joint.attrib["range"], file=fp)
