# Independent causal RGB-history matched experiment

No original VisualDrivingPolicy interface or successful9/9/12/12 checkpoint is changed. Two independent three-frame CNNs have exactly37826 parameters each. The repeated-current arm stacks `[RGB_t,RGB_t,RGB_t]`; real-past uses real captured `[RGB_t-2,RGB_t-1,RGB_t]` at0.05-second intervals. First convolution kernels are the same existing checkpoint kernels replicated and divided by3, so the repeated initializer matches the original. All other parameters are copied, and each arm has an independent fresh Adam state. This is an architecture-matched history test, not a comparison with an unequal-capacity original.

Reset starts a new explicit episode at the first ready observation. Missing left context repeats this first actual frame; no warmup, future, cross-episode, interpolation or DEV substitution is allowed. `CausalRGBBuffer` validates consecutive native frame IDs and timestamps; invalid inputs request an emergency stop at the online boundary. The policy sees only RGB history, current measured horizontal speed divided by8, and current navigation. Ground truth remains solely in teacher targets, preparation and evaluation.

Current training images, targets and ordering are the previously frozen512 actual optimized TRAIN manifest,16episodes. Histories are reconstructed from the same legal TRAIN native telemetry. Both arms have equal current-sample/batch/RGB-slot exposure; real history intentionally contains more unique context information, which is reported separately. The existing40 complete-weather DEV queries are unchanged and already used diagnostics, **not new independent tests**. All constituent RGB hashes and episode sources are checked for TRAIN/DEV leakage.

Before training the exact data/provenance hashes, original targets, cameras/weather14readback/physics, history IDs/timestamps, initialization, orderseed1511001, batch64, Adam.0003, original weighted squared loss and per-side gates are frozen. At most800 paired updates or180 shared optimization seconds, no tuning, augmentation or new TRAIN collection. Both CNNs are actually trained; all three RGB-slot gradient paths, parameter updates, optimizer save, checkpoint roundtrip and train/inference parity are checked.

Offline gate requires real history to reduce steering MAE by at least15% on **each** left/right DEV side versus repeated-current, eachside MAE<=.04,max<=.15, drive MAE regression<=.02 and no extra obvious wrong-sign outputs (|target|>.02,|prediction|>.05). Failure stops without CARLA, future test or extra training.

Only a gate pass enables a separately frozen8-reset actual Town02 road17 DEV comparison (both arms, left/right, two fixed repeats), formal camera/physics/weather14/readiness/strict route safety. At most32prep+200main steps. Realpast must achieve4/4strict goals and at least2more successes than repeatedcontrol; only then20 preregistered visual/simple controls may run. All failures remain counted. No teacher main actuation or shadow-only success claim. A loss/teacher-frame improvement is not closed-loop success. Even a pass remains usedDEV and requires future independent tests.

Commands (the ignored Manifest is copied from the existing offline environment, no install):

```bash
cp ../juliafun-weather-pairs/e2e/Manifest.toml e2e/Manifest.toml
python3 e2e/carla/causal_history_data.py --base .. --output ../carla-causal-history-evidence/run-v1
JULIA_DEPOT_PATH=/tmp/juliafun-depot:/home/ubuntu/.julia JULIA_PKG_OFFLINE=true \
 JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 /home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia --startup-file=no --project=e2e \
 e2e/run_carla_causal_fit.jl --plan ../carla-causal-history-evidence/run-v1/paths.toml \
 --output ../carla-causal-history-evidence/run-v1/fits
python3 e2e/carla/analyze_causal_history.py --run ../carla-causal-history-evidence/run-v1
```

Everything stays local. No push/upload/model replacement/new resource purchase/global dependency/security change. New evidence limit2GiB, minimum free15GiB, no implicit repeat on existing outputs. Runtime replay of already recorded native frames proves interface consistency only; it is not a new actual-control evaluation.
