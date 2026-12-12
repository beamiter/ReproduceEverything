"""Archive the dependency files used by the Julia 1.12 experiments."""

import pathlib
import shutil


def julia_environment_files(project):
    """Prefer the versioned manifest, retaining compatibility with older checkouts."""
    project = pathlib.Path(project)
    manifest = project / 'Manifest-v1.12.toml'
    if not manifest.is_file():
        manifest = project / 'Manifest.toml'
    sources = project / 'Project.toml', manifest
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(f'missing Julia environment file {source}')
    return sources


def archive_julia_environment(project, destination):
    """Preserve both source filenames and bytes in a fresh experiment directory."""
    sources = julia_environment_files(project)
    destination = pathlib.Path(destination)
    targets = tuple(destination / path.name for path in sources)
    for path in targets:
        if path.exists():
            raise FileExistsError(f'already archived {path}')
    destination.mkdir(parents=True, exist_ok=True)
    for source, target in zip(sources, targets):
        shutil.copy2(source, target)
    return targets
