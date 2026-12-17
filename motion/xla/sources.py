"""Fetch immutable upstream releases, without their evaluation data or trained runs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile


HERE = Path(__file__).resolve().parent
RELEASES = json.loads((HERE / "releases.json").read_text())


def digest(source, name):
    """Hash the training, simulation and evaluation sources, independent of absolute path."""
    package = name.removesuffix("2")
    code = [source / "train.py", source / package, source / "src" / package, source / "tools",
            source / "configs", source / "scripts", source / "native"]
    files = sorted(f for p in code if p.exists()
                   for f in ([p] if p.is_file() else p.rglob("*"))
                   if f.is_file() and f.suffix in {".py", ".toml", ".sh", ".cpp", ".h", ".cu"})
    if not files:
        raise FileNotFoundError(source)
    h = sha256()
    for f in files:
        h.update(f.relative_to(source).as_posix().encode() + b"\0")
        h.update(sha256(f.read_bytes()).digest())
    return h.hexdigest()


def verify(root, name):
    ref = RELEASES[name]
    got = digest(root / name, name)
    if got != ref["source_sha256"]:
        raise ValueError(f"{name} upstream code differs from {ref['commit']}: {got}")
    return {**ref, "name": name}


def download(root, name):
    dest = root / name
    ref = RELEASES[name]
    if not dest.exists():
        url = f"https://codeload.github.com/{ref['repo']}/tar.gz/{ref['commit']}"
        with tempfile.TemporaryDirectory(dir=root) as stage:
            archive = Path(stage) / "source.tar.gz"
            subprocess.run(["curl", "--retry", "4", "--fail", "-LsS", "-o", archive, url], check=True)
            with tarfile.open(archive, "r:gz") as tar:
                members = [m for m in tar if m.isfile()
                           and not set(Path(m.name).parts[1:]) & {"results", "figures", ".git"}
                           and not m.name.endswith((".gif", ".mp4"))]
                tar.extractall(stage, members=members, filter="data")
                tree = Path(stage) / members[0].name.split("/")[0]
            if digest(tree, name) != ref["source_sha256"]:
                raise ValueError(f"{name} source checksum mismatch")
            tree.rename(dest)
    print(name, verify(root, name)["commit"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--only", nargs="+", choices=list(RELEASES))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for entry in args.only or RELEASES:
        download(args.root, entry)
