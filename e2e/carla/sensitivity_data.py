"""Read-only selection/teacher reconstruction for a frozen visual diagnostic.

Geometry is used only to reconstruct evaluation targets. It is not an input to
any model call in run_carla_sensitivity.jl.
"""
import csv, hashlib, json, math, pathlib
from types import SimpleNamespace
from recovery_sidecar import RecoveryEnvironment
from sidecar import clipped_control, bounded_control
REGIONS = {'top': (0, 12), 'middle': (12, 32), 'bottom': (32, 40)}

def digest(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

def teacher_reference(meta, info, case, gain):
    """Run the existing teacher math on recorded measurements, without CARLA."""
    env = object.__new__(RecoveryEnvironment)
    p = meta['vehicle_pose']; v = meta['vehicle_velocity']
    transform = SimpleNamespace(location=SimpleNamespace(x=p['location'][0], y=p['location'][1]), rotation=SimpleNamespace(yaw=p['rotation_deg'][1]))
    actor = SimpleNamespace(get_transform=lambda: transform, get_velocity=lambda: SimpleNamespace(x=v[0], y=v[1]))
    env.teacher_mode = 'rear_axle_pursuit'; env.teacher_gain = gain
    env.case = case; env.previous_s = meta['route']['s']
    env.vehicle = SimpleNamespace(id=meta['vehicle_id'])
    env.last_snapshot = SimpleNamespace(find=lambda _: actor)
    env.teacher_steer_angle = math.radians(max(w['max_steer_angle'] for w in info['vehicle_physics']['wheels']))
    return RecoveryEnvironment.teacher_desired_control(env)

def selected_samples(camera_run, reference, catalog):
    camera_run, reference = pathlib.Path(camera_run), pathlib.Path(reference)
    cases = {c['id']: c for c in catalog['cases']}
    references = {c: list(csv.DictReader((reference / ('normal-' + c) / 'trace.csv').open()))[:40] for c in cases}
    samples, inputs = [], {}
    for profile in ('baseline', 'cloudless', 'no_postprocess', 'cloudless_no_postprocess'):
        for case in ('left_center', 'right_center'):
            for repetition in (1, 2, 3):
                folder = camera_run / 'episodes' / f'{profile}-{case}-r{repetition}'
                meta_path = folder / 'sensor/frames.jsonl'; info_path = folder / 'sensor/episode.json'; rows_path = folder / 'policy.csv'
                for p in (meta_path, info_path, rows_path): inputs[str(p.resolve())] = digest(p)
                meta = {m['frame']: m for m in map(json.loads, meta_path.read_text().splitlines())}; info = json.loads(info_path.read_text())
                rows = list(csv.DictReader(rows_path.open())); assert len(rows) == 40
                previous = 0.
                for row, old in zip(rows, references[case]):
                    step = int(row['step']); m = meta[int(row['source_frame'])]
                    assert step == int(old['step']) and int(row['command']) == 2
                    for value, key in [(m['ground_speed'], 'speed'), (m['route']['s'], 'source_s'), (m['route']['signed_cte'], 'source_cte'), (m['route']['signed_heading'], 'source_heading')]:
                        assert abs(value - float(old[key])) < 1e-5, (case, step, key)
                    raw = teacher_reference(m, info, cases[case], catalog['teacher_gain'])
                    desired = clipped_control(raw)[0]; recommended = bounded_control(raw, previous, .05)[0]
                    assert abs(raw[0] - float(old['teacher_raw_steer'])) < 1e-5
                    assert abs(desired - float(old['teacher_desired'])) < 1e-5
                    assert abs(recommended - float(old['teacher_recommended'])) < 1e-5
                    ppm = folder / f'frame{step:05d}.ppm'; rgb = folder / 'sensor' / m['rgb_file']; bgra = folder / 'sensor' / m['raw_file']
                    assert digest(rgb) == m['decoded_rgb_sha256'] and digest(bgra) == m['raw_bgra_sha256']
                    assert ppm.read_bytes() == b'P6\n64 40\n255\n' + rgb.read_bytes()
                    for p in (ppm, rgb, bgra): inputs[str(p.resolve())] = digest(p)
                    item = dict(id=f'{profile}-{case}-r{repetition}-s{step:02d}', case=case, profile=profile, repetition=repetition, step=step,
                        time_bin=(step-1)//10+1, speed=row['speed'], command=2, teacher_raw=raw[0], teacher_desired=desired, teacher_recommended=recommended,
                        cte=m['route']['signed_cte'], heading=m['route']['signed_heading'], progress=m['route']['s'], image=str(ppm.resolve()), tensor_sha256=row['policy_sha256'],
                        online_steer=row['shadow_steer'], online_throttle=row['shadow_throttle'], online_brake=row['shadow_brake'], online_raw_steer=row['raw_network_steer'], online_raw_drive=row['raw_network_drive'])
                    samples.append(item); previous=float(row['executed_steer'])
    assert len(samples) == 960 and len({s['id'] for s in samples}) == 960
    return samples, inputs
