"""Download official G1 assets without redistributing them. Require both checksum lists."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

HF = "datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve"
G1 = "f3b6013629c7b94f8ee93fd977b161fa8350f9bc"
DATA = "07ff8845a94d59d4195a8ac04fe918d4e6338239"
URDF = "g1_29dof_rev_1_0.urdf"
URDF_SHA = "824ce02c2c1e489aa8dece47a10fe02d1872289c0e6d01ba51abd291e66b7b2c"
XM_MANIFEST = "6d49532270538118ff4cd1c5634f7d47a7d7726d484917291d962568edf9a475"
NB_CLIPS = "955936d4628bf7eea3567d2e093ab0fddd110ec3242fad388c46492e78dcc264"
NB_G1 = "ab913d4e2441c6d6b070338906321440e8de7e80d89f0193b0a6c47a8b9399d3"
XS_MODEL = "30095c9b812e74e417a7195993b9e1823ff891151141f2dbf411f417b1dab42a"
XM_MODEL = {"meta.json": "c48efacf8e7e82f4bf5ad2587db3ec85aaabba4fd3178568198f2ca5ecfb2e3b",
            "scene.xml": "6c1c948662bd2177713bbc3f89c04d7559c952cd8354b2d1d014b7fd921de801"}
TORCH_MODEL = "f599416f2d4d5f724f34278baccb6630166e28191be5f4b221af05cbf7e86245"


def verify_file(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected asset checksum for {path}")
    return expected


def manifest(path, expected):
    verify_file(path, expected)
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            digest, name = line.split(None, 1)
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(name)
            yield name, digest


def verify_assets(root, method, evaluation=False):
    """Check the selected release's input files before the training/evaluation clock."""
    if method.startswith("xsoma"):
        return dict(model=verify_file(root / method / "assets/g1_29dof.xml", XS_MODEL))
    torch = evaluation and method in ("instanttrack", "blinkmimic")
    xm = root / ("xmimic2" if method == "xmimic2" and not evaluation else "xmimic")
    scene = root / method if torch else xm
    clips = scene / "data/lafan1_g1"
    expected = dict(manifest(xm / "tools/data_sha256.txt", XM_MANIFEST))
    files = {Path(k).name: v for k, v in expected.items() if k.endswith(".csv")}
    if len(files) != 40 or {p.name for p in clips.glob("*.csv")} != set(files):
        raise ValueError("Expected the complete 40-clip LAFAN1 G1 release")
    for name, checksum in files.items():
        verify_file(clips / name, checksum)
    if method == "nablamimic":
        nb = root / method / "scripts"
        if files != dict(manifest(nb / "lafan1_g1.sha256", NB_CLIPS)):
            raise ValueError("LAFAN1 manifest mismatch")
        for name, checksum in manifest(nb / "menagerie_unitree_g1.sha256", NB_G1):
            verify_file(root / "mujoco_menagerie" / name, checksum)
        return dict(clips=NB_CLIPS, model=NB_G1)
    for name, checksum in expected.items():
        if not name.endswith(".csv"):
            path = scene / "data/g1_description/meshes" / Path(name).name if torch else scene / name
            verify_file(path, checksum)
    if torch:
        model = verify_file(scene / "data/g1_description/g1_29dof.xml", TORCH_MODEL)
    else:
        model = {k: verify_file(scene / "assets/g1" / k, v) for k, v in XM_MODEL.items()}
    return dict(clips_and_meshes=XM_MANIFEST, model=model)


def fetch(item):
    path, digest, urls = item
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        try:
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                file = Path(tmp) / path.name
                with urlopen(url, timeout=60) as src, file.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if sha256(file.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Wrong SHA256 for {path.name}")
                file.replace(path)
                print("verified", path.name, flush=True)
                return
        except (OSError, ValueError) as e:
            errors.append(str(e))
    raise RuntimeError(f"{path}: {errors}")


def prepare(root, nabla=True, workers=6):
    xm = root / "xmimic"
    nb = root / "nablamimic/scripts"
    clips, files = {}, []
    for name, digest in manifest(xm / "tools/data_sha256.txt", XM_MANIFEST):
        short = Path(name).name
        if name.endswith(".csv"):
            asset = "g1/" + short
            clips[short] = digest
        else:
            asset = "robot_description/g1/meshes/" + short
        urls = [f"https://{host}/{HF}/{rev}/{asset}" for rev in (DATA, "main")
                for host in ("huggingface.co", "hf-mirror.com")]
        files.append((xm / name, digest, urls))
    if len(clips) != 40 or len(files) != 75:
        raise ValueError("Expected the XMimic release manifest (40 clips and 35 meshes)")
    if nabla:
        if clips != dict(manifest(nb / "lafan1_g1.sha256", NB_CLIPS)):
            raise ValueError("NablaMimic and XMimic require different clips")
        for name, digest in manifest(nb / "menagerie_unitree_g1.sha256", NB_G1):
            urls = [f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{G1}/{name}",
                    f"https://cdn.jsdelivr.net/gh/google-deepmind/mujoco_menagerie@{G1}/{name}"]
            files.append((root / "mujoco_menagerie" / name, digest, urls))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fetch, files))
    print(f"All {len(files)} SHA256 digests match ({len(clips)} LAFAN1 clips).")


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(src.resolve(), target_is_directory=True)
    elif dst.resolve() != src.resolve():
        raise FileExistsError(f"{dst} already exists and points to different data")


def share(root, torch_python=None):
    xm = root / "xmimic"
    if (root / "xmimic2").is_dir():
        for rel in ("data/lafan1_g1", "assets/g1/assets/meshes"):
            link(xm / rel, root / "xmimic2" / rel)
    if torch_python is None:
        return
    blink = root / "blinkmimic"
    desc = blink / "data/g1_description"
    link(xm / "data/lafan1_g1", blink / "data/lafan1_g1")
    link(xm / "assets/g1/assets/meshes", desc / "meshes")
    urls = [f"https://{host}/{HF}/{DATA}/robot_description/g1/{URDF}"
            for host in ("huggingface.co", "hf-mirror.com")]
    fetch((desc / URDF, URDF_SHA, urls))
    subprocess.run([torch_python, "tools/urdf_to_mjcf.py"], cwd=blink, check=True)
    if (root / "instanttrack").is_dir():
        link(blink / "data", root / "instanttrack/data")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="directory containing the pinned upstream sources")
    p.add_argument("--no-nabla", action="store_true", help="only download XMimic/BlinkMimic data")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--torch-python", type=Path, help="interpreter in the locked BlinkMimic environment")
    args = p.parse_args()
    prepare(args.root, not args.no_nabla, args.workers)
    share(args.root, args.torch_python.absolute() if args.torch_python else None)
