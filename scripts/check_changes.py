"""Select offline checks from local Git changes. No archived results are reused."""

import os
import pathlib
import subprocess


def changed_paths(root, revision):
    # Hooks can export a different repository, index or object store. Keep
    # user settings but always inspect this checkout and its own working tree.
    env = os.environ.copy()
    for key in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_COMMON_DIR', 'GIT_INDEX_FILE', 'GIT_PREFIX',
                'GIT_OBJECT_DIRECTORY', 'GIT_ALTERNATE_OBJECT_DIRECTORIES', 'GIT_NAMESPACE',
                'GIT_QUARANTINE_PATH', 'GIT_SHALLOW_FILE', 'GIT_IMPLICIT_WORK_TREE'):
        env.pop(key, None)

    def git(*args):
        proc = subprocess.run(['git', '-C', str(root), *args], env=env, capture_output=True)
        if proc.returncode:
            raise ValueError(f'git {args[0]} failed: {os.fsdecode(proc.stderr).strip()}')
        return proc.stdout

    top = os.fsdecode(git('rev-parse', '--show-toplevel').removesuffix(b'\n'))
    if not os.path.samefile(root, top):
        raise ValueError('the checkout must be at the Git worktree root')
    base = git('rev-parse', '--verify', '--end-of-options', revision + '^{commit}').strip().decode('ascii')
    # Compare the actual worktree, including staged edits. A rename must select
    # tests for both the old and the new location. File names may contain LF.
    tracked = git('diff', '--name-only', '--no-renames', '--no-ext-diff', '-z', base, '--')
    others = git('ls-files', '--others', '--exclude-standard', '-z')
    return base, sorted({os.fsdecode(name) for name in (tracked + others).split(b'\0') if name})


# Direct project dependencies come from each command's --project below.
# Also cover code loaded via include(), independent audits and fixture readers.
_EXTRA = {
    'traj': {'drive_lab', 'motion_replay'},
    'diffusion': {'drive_lab', 'flow_consistency'},
    'rl': {'runner'},
    'exp': {'flow_consistency', 'rollout_consistency'},
    'e2e': {'python'},
    'ankle': {'ankle', 'planned_ankle', 'ankle_notebook'},
    'motion': {'supervisualmimic'},
    'desktop_visual': {'desktop_visual', 'waterlily', 'waterlily_lifecycle'},
    'waterlily': {'waterlily_lifecycle'},
    'unitree': {'robotics_lab'},
    'supervisualmimic': {'robotics_lab'},
    'rpl': {'robotics_lab'},
}
_GRIDWORLD = {'gridworld_stability', 'gridworld_scale', 'gridworld_refresh',
              'checkpoint_selection', 'gridworld_transfer', 'gridworld_picker', 'gridworld_budget'}


def project_suites(rows, policies):
    projects = {key: set(value) for key, value in _EXTRA.items()}
    for suite, command in rows:
        for arg in command:
            if arg.startswith('--project='):
                project = pathlib.Path(arg.split('=', 1)[1]).name
                projects.setdefault(project, set()).add(suite)
    for project in policies:
        projects[project].add('policy_audit')
    # The diffusion module imports embedding, including when loaded by labs.
    projects['embedding'].update(projects['diffusion'])
    return projects


def consumers(path, projects, all_suites):
    directory, _, name = path.partition('/')
    if directory in projects:
        return projects[directory]
    if path == 'shared/flow_steps.jl':
        return projects['diffusion'] | projects['exp']
    if path in ('shared/returns.jl', 'shared/policy_terms.jl', 'shared/categorical_projection.jl',
                'shared/test_returns.jl'):
        return projects['rl'] | projects['exp']
    if path in ('docs/NOTEBOOKS.md', 'scripts/notebook_inventory.jl'):
        return {'inventory'}
    if path == 'scripts/repository_walk.jl':
        return {'core', 'inventory'}
    if path in ('scripts/check_all.py', 'scripts/test_entry.jl'):
        return all_suites
    if (path.startswith(('scripts/', 'evidence/rl-')) and path.endswith(('.py', '.txt'))
            or path.startswith('evidence/rl-apex/review/')):
        return {'runner'}
    if path in ('evidence/drive-lab/manual.csv', 'examples/replay_drive.jl'):
        return {'drive_lab'}
    if directory == 'benchmarks':
        if path == 'benchmarks/motion_fixtures.jl':
            return projects['traj']
        if path == 'benchmarks/astar_clearance.jl':
            return {'astar_optimal'}
        if path == 'benchmarks/bicycle_pullback.jl':
            return {'core', 'drive_lab'}
        if name.endswith('.jl') and name[:-3] in all_suites:
            return {name[:-3]}
    if path.startswith('evidence/gridworld-'):
        return _GRIDWORLD
    if directory == 'examples':
        if name == 'lab_export.jl':
            return {'drive_lab', 'motion_lab', 'motion_replay'}
        for stem, suites in (('motion_lab', {'motion_lab', 'motion_replay'}),
                             ('drive_lab', {'drive_lab'}), ('robotics_lab', {'robotics_lab'}),
                             ('policy_audit', {'policy_audit'}), ('core_demo', {'core_example'}),
                             ('transformer_copy', {'transformer_copy'})):
            if name.split('.')[0] in (stem, 'test_' + stem, 'check_' + stem):
                return suites
        # The optional browser checks share fixtures and helpers with the
        # corresponding GridWorld exporters, but omit "gridworld" in the name.
        viewer_checks = {f'check_{topic}_viewer.py'
                         for topic in ('stability', 'scale', 'refresh', 'transfer', 'budget')}
        if 'gridworld' in name or 'checkpoint_selection' in name or name in viewer_checks:
            return _GRIDWORLD | (projects['rl'] if name.endswith('.jl') else set())
        if name.startswith(('apex_', 'r2d2', 'test_apex_', 'test_r2d2', 'rl_delayed_choice')):
            return projects['rl']
    # Unknown inputs (including new packages and shared files) get full coverage.
    return all_suites


def affected_suites(paths, rows, policies):
    projects = project_suites(rows, policies)
    all_suites = {suite for suite, _ in rows}
    targets = set()
    for path in paths:
        targets.update(consumers(path, projects, all_suites))
        # Repository syntax and Pluto scans span Julia packages.
        if path.endswith('.jl'):
            targets.update(('core', 'inventory'))
        if path.endswith('.toml'):
            targets.add('core')
    return [suite for suite, _ in rows if suite in targets]
