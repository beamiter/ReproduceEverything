# Causal image-history matched experiment results

**Offline gate failed; no new CARLA model-control evaluation was run. No closed-loop improvement is claimed.** The two candidates are independent diagnostics; original9/9/12/12 and the original VisualDrivingPolicy interface remain unchanged.

## Frozen experiment and lineage

- Original base commit: `7c82cdbc73fc9ed4cf5b100b818526ec1ba42a17`. Pre-training implementation correction: `fd584306879a0f7f9a6153f9186ec0d6e15f64b0`.
- Actual current TRAIN manifest is exactly the previous512 slots/targets, from16legal TRAIN episodes, with192left,192right,128straight. Real past RGB comes from those same episodes only.
- Both arms use the same37826-parameter9channelCNN, same initial parameter hash, independent fresh Adam states, original weighted squared loss/tanh outputs, batch64, learningrate.0003, orderseed1511001, unchanged preprocessing/labels. No data/augmentation/hyperparameter search.
- The repeated-current arm receives `[RGB_t,RGB_t,RGB_t]`; real-past receives captured `[RGB_t-2,RGB_t-1,RGB_t]`, oldest first at.05s spacing, horizon.10s. Original first-layer kernels are replicated/divided by3; repeated initialization reproduces the original3channel model within2e-6.
- Reset padding repeats the first actual ready frame;32TRAIN and12DEV RGB slots are padded. No warmup, interpolation, future or cross-episode frame is borrowed.
- Current training examples remain512. Repeated arm has512uniqueRGB, history arm1400uniqueRGB, all legal TRAIN; this additional context information is the intended intervention, **not**1400independent labeled examples. Both have equal current-sample exposure and three RGB-slot exposures per sample.
- DEV is the unchanged40already-used complete-weather queries:20left/20right, fourepisodes, Town02road17. This is not a new blindtest. TRAIN/DEV overlap across all constituent RGB hashes and episode identities is0.
- Real native rawBGRA→RGB decoding, dimensions, raw/tensor hashes, actor/sensor/frame/world timestamp consistency, all14actual weather values, camera mounting/attributes, normalized vehicle physics/settings and speed units are verified. Teacher labels are recomputed exclusively offline, maxdelta0.
- Network inputs are nine RGB channels, current measured speed/8 and current navigation. Route state, teacher/controller state, targets or future frames are not model inputs.

## Fixed budget actually consumed

Both arms completed800updates,51200current-sample exposures and153600RGB-slot exposures each. Every current slot was exposed100times. All1600logged batch hashes replay exactly using Julia1.12.6 MersenneTwister1511001; the altered-hash negative control was rejected without producing a false proof. Shared optimization time was57.260273s, below180s; stop was the preregistered800update budget. No extra epoch, seed, checkpoint selection or extension occurred.

## Preregistered DEV decision

The real-history arm had to improve **each** side steeringMAE by>=15%, eachsideMAE<=.04,max<=.15, driveMAE regression<=.02, and no additional obvious wrong signs (|target|>.02,|prediction|>.05). Results:

|Side|Arm|Steering MAE|Steering max|Drive MAE|Raw / obvious wrong signs|
|---|---|---:|---:|---:|---:|
|left|repeated_current|0.06046288|0.11305656|0.15752186|0 / 0|
|left|real_past|0.05163596|0.10383648|0.14951167|0 / 0|
|right|repeated_current|0.06256212|0.10454953|0.01192293|0 / 0|
|right|real_past|0.06544282|0.08592996|0.01034890|0 / 0|

Left improves14.599%, below the registered15% cutoff and above.04absoluteMAE. Right regresses4.605%. Neither side passes; maximum/drive/sign checks pass, but cannot substitute for failed primary checks. Thresholds are not relaxed. Both sides have only20correlated frames from twoepisodes each, not20independent trials.

## Train and initial-versus-final evidence

|Arm|Scope|Initial steering MAE|Final steering MAE|Initial weighted loss|Final weighted loss|
|---|---|---:|---:|---:|---:|
|repeated_current|train|0.00956072|0.01374395|0.00014056|0.00016540|
|repeated_current|development|0.05106356|0.06151249|0.00181256|0.00260794|
|real_past|train|0.01190757|0.01156890|0.00018962|0.00013525|
|real_past|development|0.04546719|0.05853940|0.00150272|0.00226092|

Both final candidates are worse on overall DEV steering error than their own initialization. No initial/early checkpoint is retrospectively selected. Real-history TRAIN loss falls, yet DEV tracking worsens; fit loss is not a driving result. Repeated-control final loss is also retained even though it does not improve. Finite800updates do not prove mathematical inexpressibility, insufficient capacity, or that all temporal designs fail.

Final TRAIN steering MAE byside:

|Arm|Left192|Right192|Straight128|
|---|---:|---:|---:|
|repeated_current|0.01228513|0.01228860|0.01811523|
|real_past|0.00898356|0.01201081|0.01478406|

Full teacher/learner, positive/negative/nearzero target parts, max errors and raw/obvious sign counts remain in `fits/*/result.toml` and `offline-analysis.json`; no group or failure was removed.

## Interface, optimization and replay proof

- Julia interface tests20/20: explicit reset/ownership copies, exact left padding, old/current RGB order, rejection of stale/skipped/cross-episode/nonfinite frames and bad timestamps; matched37826parameter count; repeated-initializer equivalence; finite/nonzero true CNN gradients in all three temporal slots and actual parameter changes. The checker entrypoint is included by the unit regression.
- Python185/185, including causal missing/native-timestamp/padding and per-side gate regression.
- Real-data pipeline:552frozen native windows reconstructed through the same `CausalRGBBuffer` intended for online use are bitwise identical to frozen offline stacks, resetpadding exact.
- Frozen trained models:1104single-window forwards and4batch forwards, maxdifferences repeated 2.086162567138672e-07 / realpast 2.5331974029541016e-07. Parameters unchanged. This replays recorded real sensor frames; **it does not actuate a car or obtain new action-dependent images**.
- All three encoder slot gradients are nonzero for both arms; firstnorms and CNN changes are recorded. Real-past firstgradients differ across time slots; repeated-current gradients are equal, consistent with the intended input intervention.
- Both diagnostic checkpoints preserve current optimizer state. Checkpoint parameter/output roundtrip and train/inference mode parity are exact. The old optimizer trajectory is not claimed to have been restored.

## Gated work not executed and remaining boundaries

The offline gate failed, so the predeclared8-reset real-policy comparison and conditional20visual/simple controls were not run. Therefore collision, lane/route success or closed-loop benefit for these candidates is **not measured**. No futuretest was read. The old single-frame CARLA runner/interface remains unchanged; these independently typed `causal_rgb3` diagnostic checkpoints are not replacements for it. A dedicated live driver for this new type and its actual-control evidence would belong to a gate-passing later phase; do not feed these diagnostic files into the old single-frame launch command or call recorded-window replay a live evaluation.

This one warm-start/short-window/early-convolution scheme did not meet the required bilateral DEV improvement. It does not identify a unique failure cause or exclude longer/differently encoded history. No further learning, data collection, window/gain/seed tuning or simulation was appended. Successful old checkpoints remain intact.

## Preflight correction, preservation and cost

The first raw-window checker failed before any optimizer update because Julia cannot attach a docstring to `include(...)`. Its failure log/source-v1 are retained. A comment-only entrypoint fix plus unit coverage and bounded orchestration were recorded in `contract-source-v2.json` **before training**. Original protocol/data/currenttargets/seeds/gates were hash-verified unchanged. Current corrected source is in `source-v2`. There was no refreeze/reselection of images and no training restart.

4protectedmodel hashes and8old worktree states remain unchanged;2270prior deliverable hashes verified.3498frozen inputs and231frozen source/environment files verified unchanged after experiment. No CARLA container/actor was created in this phase; CPU child processes completed,25200/25201 have no listeners. Evidence and checkpoint/data binaries remain local; no push/upload/new paid resource/global dependency/security change. Final evidence size/free disk are in the root delivery report. No remaining execution/permission blocker.

## Reproduce and inspect

See [protocol/data/training commands](CARLA_CAUSAL_HISTORY.md). Additional proofs:

```bash
julia --startup-file=no --project=e2e e2e/test_carla_causal_history.jl
julia --startup-file=no --project=e2e e2e/check_carla_causal_history.jl --root <new frozen study> --mode data
julia --startup-file=no --project=e2e e2e/check_carla_causal_history.jl --root <completed study> --mode replay
julia --startup-file=no e2e/replay_carla_history_exposure.jl --ledger <study>/fits/updates.csv --output <new-proof.toml>
```

All include `JULIA_DEPOT_PATH=/tmp/juliafun-depot:/home/ubuntu/.julia`, offline package mode and single CPU/BLAS thread as in the protocol. The exact completed local evidence root is `/home/ubuntu/Documents/Codex/2026-10-21/task-3/carla-causal-history-evidence/run-v1`: frozen manifests/protocol/conditional-live order and hashes, raw-frame source records, derived tensors, all loss/gradient/batch logs, both final optimizer checkpoints and predictions, offline gates, data/model replay proofs and source snapshots.
