"""Bounded ZIP transport for trusted R2D2 run files. No Julia deserialization."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import zipfile


MAX_BYTES = 16 * 1024 * 1024
# At most 19 checkpoints, one log and progress file per advancing attempt.
MAX_FILES = 64
MEMBER = re.compile(r'run\.json|attempt-[1-9][0-9]*\.(?:log|progress)|checkpoint-[1-9][0-9]*\.jls')
MANIFEST = 'manifest.json'


def _valid_name(name):
    return isinstance(name, str) and len(name) <= 255 and MEMBER.fullmatch(name)


def _manifest(files):
    if 'run.json' not in files or not all(map(_valid_name, files)):
        raise ValueError('unexpected or missing R2D2 archive member')
    hashes = {name: sha256(data).hexdigest() for name, data in files.items()}
    record = {'format': 'r2d2-cue-transfer-v1', 'sha256': hashes}
    return (json.dumps(record, sort_keys=True) + '\n').encode()


def write_archive(path: Path, files: dict[str, bytes]):
    """Publish a private, reproducible archive without replacing any existing path."""
    if len(files) >= MAX_FILES or sum(map(len, files.values())) > MAX_BYTES:
        raise ValueError('R2D2 archive too large')
    manifest = _manifest(files)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED) as archive:
            for name, data in [(MANIFEST, manifest), *sorted(files.items())]:
                # ZipInfo defaults to a fixed timestamp rather than the local clock.
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o600) << 16
                archive.writestr(info, data)
        if tmp.tell() > MAX_BYTES:
            raise ValueError('R2D2 archive too large')
        tmp.flush()
        os.link(tmp.name, path)


def _read_members(archive):
    entries = archive.infolist()
    if len(entries) > MAX_FILES or sum(entry.file_size for entry in entries) > MAX_BYTES:
        raise ValueError('R2D2 archive too large')
    files = {}
    for entry in entries:
        name = entry.orig_filename
        if name in files or (name != MANIFEST and not _valid_name(name)):
            raise ValueError('duplicate or invalid R2D2 archive member')
        if (stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                or entry.external_attr & 0x10 or entry.compress_type != zipfile.ZIP_STORED
                or entry.compress_size != entry.file_size or entry.flag_bits & 1):
            raise ValueError(f'expected an uncompressed regular file: {name}')
        files[name] = archive.read(entry)
    # Compare canonical bytes to reject duplicate keys, missing or extra files,
    # incompatible versions and damaged payloads. This does not establish trust.
    manifest = files.pop(MANIFEST, None)
    if manifest != _manifest(files):
        raise ValueError('invalid R2D2 archive manifest or file digest')
    return files


def read_archive(path: Path, *, expected_sha256=None) -> dict[str, bytes]:
    """Read only permitted, verified members into memory. Never extract paths."""
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError('expected a regular R2D2 archive file')
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(fd, 'rb') as source:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
            raise ValueError('expected a bounded regular R2D2 archive file')
        # Verify and parse the same bytes even if the download path changes.
        data = source.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError('R2D2 archive too large')
    if expected_sha256 is not None and sha256(data).hexdigest() != expected_sha256.lower():
        raise ValueError('archive SHA-256 differs from the supplied digest')
    try:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            return _read_members(archive)
    except (zipfile.BadZipFile, EOFError, RuntimeError) as exc:
        raise ValueError('invalid R2D2 ZIP archive') from exc
