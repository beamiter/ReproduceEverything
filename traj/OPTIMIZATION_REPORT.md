# TOTG / TOPICO — SOTA track

## Verdict

**Feature-complete vs Ruckig Community / TopiCo** for third-order OTG on this
Julia codebase: closed-form rest→rest, multi-start extremal Newton, bridge
recovery, geometric phase sync, interception, order reduction, blocked-duration
probing, control-cycle duration snap, and Monte-Carlo stress (≥98% rest-to-rest).

Not a byte-for-byte Ruckig port (no degree-6 profile polynomial tables); the
hot path is analytic + multi-start Newton + bridge, which is the practical SOTA
pattern for a maintainable Julia implementation.

## Capability matrix

| Capability | Ruckig / TopiCo | JuliaFunTraj |
| --- | --- | --- |
| 7-phase jerk-limited OTG | ✓ | ✓ analytic + multi-start Newton |
| Asymmetric V/A/J | ✓ | ✓ |
| Time sync (V/A/J scale) | ✓ | ✓ `SyncLimits` |
| Wait sync | TopiCo | ✓ `SyncWait` |
| Phase sync (straight line) | ✓ | ✓ `synchronize_phase` |
| Brake out-of-limit start | ✓ | ✓ |
| Partial targets | TopiCo | ✓ `NaN` DoF |
| Order reduction `J=∞` | ✓ | ✓ |
| Interception | TopiCo | ✓ `solve_intercept` |
| Blocked durations | ✓ | ✓ `blocked_duration_intervals` |
| Duration discretization | ✓ | ✓ `duration_discretize` |
| Safe Newton roots | ✓ | ✓ `safe_newton_root` |
| Random stress | 1e9 suite | ✓ `stress_random_totg` (≥98% rest CI) |
| Degree-6 closed profiles | ✓ | △ multi-start + bridge instead |
| Formal optimality proof | ✓ | ✗ |

## Run

```bash
cd traj && julia --project=. traj_final_test.jl
```
