"""Measured readiness for a bounded diagnostic; never supplies policy features."""
import math
from route_scenarios import angle

MAX_PREP_TICKS = 20
ROLLIN_DEADLINE = 16
REQUIRED_FREE_TICKS = 3


def readiness_failures(state, case, settled):
    """Keep the previous primary state bounds, adding full-pose checks."""
    failures = []
    values = [state[k] for k in ('speed', 's', 'signed_cte', 'signed_heading', 'z', 'pitch', 'roll')]
    if not all(math.isfinite(v) for v in values):
        return ['nonfinite_state']
    profile=case.get('readiness_profile','recovery')
    if profile not in ('recovery','center'):raise ValueError('unknown readiness profile')
    ranges = dict(speed=(2.75, 3.25), signed_cte=(-.15,.15) if profile=='center' else (.55, .9),
                  s=(1.8, 3.8) if case['probe_stage'] == 'early' else (4.8, 7.8),
                  signed_heading=(-.03,.03) if profile=='center' else (-.15, -.02) if case['probe_heading'] == 'negative' else (0., .15))
    for key, (lo, hi) in ranges.items():
        if not lo <= state[key] <= hi:
            failures.append(key)
    if abs(angle(state['signed_heading'] - math.radians(case['target_yaw_deg']))) > math.radians(1.5):
        failures.append('assigned_heading_residual')
    for key, limit in [('z', .02), ('pitch', .5), ('roll', .5)]:
        if abs(state[key] - settled[key]) > limit:
            failures.append('settled_' + key)
    if state['terminal']:
        failures.append('physical_terminal')
    if profile=='center' and state.get('footprint_lane_ok') is not True:
        failures.append('whole_footprint_lane')
    return failures


class ReadyGate:
    """A failed observation clears only the streak, never the tick/reset budget."""
    def __init__(self, max_ticks=MAX_PREP_TICKS):
        if not isinstance(max_ticks,int) or not 4 <= max_ticks <= 32:
            raise ValueError('bounded preparation budget required')
        self.max_ticks = max_ticks
        self.ticks = 0
        self.streak = 0
        self.ready = False
        self.frame = None
        self.last_failures = ['not_prepared']

    def observe(self, frame, failures, free):
        if self.ready or self.ticks >= self.max_ticks:
            raise ValueError('preparation exhausted or already complete')
        self.ticks += 1
        self.last_failures = list(failures)
        self.streak = self.streak + 1 if free and not failures else 0
        self.ready = self.streak >= REQUIRED_FREE_TICKS
        if self.ready:
            self.frame = frame
        return self.ready

    def require_main(self, current_frame):
        if not self.ready or current_frame < self.frame:
            raise ValueError('main window prohibited: measured readiness not established')


def landing_plan(points, nominal_s, offset, yaw_deg, measured_speed, dt, progress_bounds=None):
    """One declared kinematic reanchor; accuracy must subsequently be measured."""
    if not math.isfinite(measured_speed) or not 2.75 <= measured_speed <= 3.25:
        raise ValueError('natural measured speed required before reanchor')
    a, b = next((a, b) for a, b in zip(points, points[1:]) if a['s'] <= nominal_s <= b['s'])
    s = b['s'] - .05
    if progress_bounds is not None:
        lo,hi=progress_bounds
        if not all(math.isfinite(v) for v in (lo,hi)) or hi-lo<=.1:raise ValueError('invalid declared progress bounds')
        s=min(s,hi-.05)
        if not lo+.05<=s<=hi-.05 or s<=a['s']:raise ValueError('no valid landing in reference segment/window')
    if s <= a['s']:
        raise ValueError('reference segment too short')
    t = (s - a['s']) / (b['s'] - a['s'])
    theta = math.atan2(b['y'] - a['y'], b['x'] - a['x'])
    yaw = theta + math.radians(yaw_deg)
    speed = min(measured_speed, 3.)  # never raise the requested speed
    travel = speed * dt * (1 + REQUIRED_FREE_TICKS)
    return dict(landing_s=s, reference_yaw_deg=math.degrees(theta), yaw_deg=math.degrees(yaw),
                x=a['x']+t*(b['x']-a['x'])-offset*math.sin(theta)-travel*math.cos(yaw),
                y=a['y']+t*(b['y']-a['y'])+offset*math.cos(theta)-travel*math.sin(yaw),
                velocity=[speed*math.cos(yaw), speed*math.sin(yaw), 0.],
                nominal_s=nominal_s, backprojection_seconds=dt*(1+REQUIRED_FREE_TICKS))
