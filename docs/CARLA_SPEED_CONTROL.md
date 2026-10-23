# Frozen longitudinal-control DEV diagnosis

This stage executes the previous `NEXT_SPEED_CONTROL_PROTOCOL.json` without training or changing model weights. It is eight real Town02 road17 resets: left/right × two registered repeats × original neural drive / explicit own-speed governor. The same frozen model supplies steering in both arms. The governor arm is a hybrid diagnostic, **not** an image-to-all-control neural policy upgrade.

The only action change is `drive = clip(.7*(3-measured_horizontal_speed), -1, .6)` for the governor arm. The original learned signed drive remains logged. Both arms retain the original steering clip and slew limit, camera, physics, whole-footprint initialization gate, fixed 0.05-second steps, route/goal/recovery/collision/lane scoring, and the 200-main-step bound. Preparation uses the existing teacher and explicit reanchor; main control has no teacher queries or labels. Truth is used only for setup and retrospective evaluation. Policy inputs remain actual RGB, measured speed and navigation2.

Freeze before launch:

```bash
cp ../juliafun-weather-pairs/e2e/Manifest.toml e2e/Manifest.toml
python3 e2e/carla/speed_control_experiment.py --action freeze --base .. --output ../carla-speed-control-evidence/run-v1
JULIA_DEPOT_PATH=/tmp/juliafun-depot:/home/ubuntu/.julia JULIA_PKG_OFFLINE=true \
  python3 e2e/carla/speed_control_experiment.py --action run --output ../carla-speed-control-evidence/run-v1
python3 e2e/carla/analyze_speed_control.py --run ../carla-speed-control-evidence/run-v1
```

The exact eight-order list and checkpoint hash are inherited from the proposal; no new seed selection. All fourteen weather values must be read back within 1e-4 before a captured frame can return to Julia. Every reset is counted, including unready starts with zero main steps. No retries/extra resets, training, future-test reads, new downloads, or model replacement. The pinned local CARLA runtime uses task-owned loopback ports25200/25201, Epic rendering, no traffic and fixed green lights. Stage disk budget256MiB, overall new evidence/runtime budget2GiB, minimum free15GiB. Native wall1800s and replay600s.

Pairing requires the original measured-ready state tolerances: speed.15m/s, progress.25m, cte.06m, wrapped heading1.5°, z.02m, pitch/roll.5°. Full3D poses are recorded; horizontal location.25m and wrapped yaw1.5° also checked. Same seeds do not imply identical pixels. Frame/context hashes, live-to-offline outputs, actual submitted/rate-limited controls, frame/timestamp alignment and cleanup are audited.

The report retains every episode and failure; it reports speed tracking, static teacher steering error recomputed **offline**, raw/requested/applied actions, progress, full strict success, collisions, lane events, timeout, recovery, latency and paired residuals. Means weight episodes equally; common first min-length windows supplement variable termination lengths. Fewer than4/4 governor strict successes fails the upgrade gate. If all pairs are valid and speed MAE falls at least30% yet the strict gate still fails, longitudinal error alone is insufficient for this DEV task. A pass still requires separate visual and independent-test gates. No inference of unique causality or broad driving ability is made.
