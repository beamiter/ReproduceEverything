# Longitudinal-only paired CARLA DEV diagnosis results

This is a fixed-weight **hybrid-control diagnostic**, not an end-to-end driving upgrade. All eight registered attempts were executed once; no training, new seed, additional reset or future-test read.

## Registered run

- Base: `544f2c5b0e71904500eea4bc594193072ecf439c`; frozen implementation: `6ec5527a681df78f50fcbba47e5a1815d895ff65`.
- Same checkpoint both arms: `4a2fbf6a91af4ae9d772823c9840a92486d99209c0f0223ae9c70cb69d532614`. The original9/9 and12/12 successful models remain unchanged.
- Town02 road17, left/right, two repeats each, the previously registered interleaved eight-order list. Original neural steer+drive versus the same neural steer with `clip(.7*(3-measured_speed),-1,.6)`.
- Teacher and explicit reanchor only in preparation (max32 ticks). Main inference uses actual64×40 RGB, measured horizontal speed and navigation2; no teacher query, map truth or route error enters the model.
- Existing official CARLA0.9.16 pinned digest, Epic, dt.05s; no traffic and24 fixed-green signals. The route and entire-footprint safety gates are unchanged.

## Primary outcome

`hybrid_goal_gate_failed_no_predefined_speed_effect`. Both arms0/4 strict goals; all eight terminated for lane invasion, zero collision and zero timeout. All8/8 preparation gates and4/4 initial pairing checks passed.

|Side|Longitudinal arm|Strict goals|Speed MAE (m/s)|Raw steering MAE|Mean full-route completion|Lane-terminated|
|---|---|---:|---:|---:|---:|---:|
|left|normal|0/2|0.276999|0.129184|30.95%|2/2|
|left|governor|0/2|0.237227|0.163468|30.03%|2/2|
|right|normal|0/2|0.244540|0.132508|31.81%|2/2|
|right|governor|0/2|0.245389|0.136890|32.48%|2/2|

Speed MAE is measured against3m/s. Steering error is the raw model output versus the static-clipped production teacher recomputed **offline on each actual recorded source state**, not a teacher signal supplied during inference. Applied-versus-rate-limited teacher errors and every raw/requested/applied action remain in the full ledger. Route completion is projected progress on the registered full route, not integrated distance. Briefly satisfying recovery is distinct from reaching the goal.

Equal-episode aggregate speed MAE:0.260770→0.241308m/s (7.46% reduction), below the preregistered30% effect threshold. Aggregate steering MAE:0.130846→0.150179. Mean route completion:31.38%→31.25%. Thus this specific governor substitution does not solve the failure. Because the intended speed-effect threshold was **not reached**, this is not a clean rejection of every possible longitudinal-control explanation or a proof that speed is irrelevant.

## All eight attempts

|Order|Side|Repeat|Arm|Ready|Main steps|Final progress m|Goal distance m|Final cte m|Final heading rad|Strict result|
|---:|---|---|---|---|---:|---:|---:|---:|---:|---|
|1|right|repeat_2|normal|True|23|6.2971|12.7849|-0.1467|-0.3075|lane invasion|
|2|left|repeat_2|governor|True|33|7.3917|16.8476|0.3385|0.2057|lane invasion|
|3|right|repeat_1|governor|True|23|6.2863|12.8027|-0.1646|-0.3105|lane invasion|
|4|left|repeat_1|normal|True|29|7.5797|16.6973|0.3313|0.1928|lane invasion|
|5|left|repeat_1|governor|True|35|7.6643|16.6180|0.3287|0.2360|lane invasion|
|6|left|repeat_2|normal|True|32|7.9403|16.3815|0.3006|0.2178|lane invasion|
|7|right|repeat_2|governor|True|23|6.2905|12.7946|-0.1549|-0.3088|lane invasion|
|8|right|repeat_1|normal|True|21|6.0211|13.0252|-0.1338|-0.2749|lane invasion|

## Pairing, image and control evidence

- All four pairs have exactly zero recorded speed, s, cte, heading, xyz, pitch/roll/yaw and measured camera-matrix deltas at main entry. All655 captured frames read back the declared14-field weather within tolerance; observed weather max delta0.
- Same recorded initial pose/speed still does not yield identical pixels: initial normalized RGB RMS differences 0.017624, 0.017229, 0.024063, 0.020303. These two-repeat DEV comparisons retain known rendering-history noise; pair outcome differences are not a unique causal estimate of longitudinal effects.
- Same camera attributes and normalized vehicle physics across all8 episodes; no external dynamic actors. Native camera-mount matrix residual max 3.528274226027861e-05.
- All219 main steps verified realRGB→Julia inference→bounded batch VehicleControl→next native frame with exactly+1frame and.05s timestamp. Requested and actuator-limited submissions agree. Teacher labels are absent from inference transport and teacher queries are prohibited.
- One offline batch over all219 saved actual input tensors/context hashes reproduces online raw steering and neural drive within 1.7136335372924805e-07; model parameters unchanged. This replay check is not an additional closed-loop success.
- Latency across219 CPU inference/control calls: median 0.288648ms, p95 1.764038ms, max 1012.251986ms. Maximum includes cold Julia compilation; synchronous fixed-step simulation pauses during inference. These are not real-time deadline guarantees or a performance-improvement claim.

## Descriptive mechanism evidence and next minimal candidate

The predeclared score is unchanged. In the saved step10 record of **all8 episodes**, the applied steering equals the model request and its magnitude is below the retrospective teacher target. Right examples: model+0.107…+0.141 versus static teacher+0.277…+0.284. Left examples: model−0.059…−0.096 versus teacher−0.136…−0.161. Subsequent targets grow in magnitude while policy outputs generally remain small, heading error accumulates, and the car footprint crosses the lane. This locates a steering-tracking deficit in these trajectories; it is not proof of one learning cause, and offline teacher targets are counterfactual actions, not observed teacher success from these learner states. All frames, not just examples, are preserved.

No deterministic actuator/interface/label bug was found in this run. Do not change limits, tune the governor or declare a hybrid upgrade. A minimal next learning candidate is a **causal previous-image feature/difference**, compared with zero-history under the same architecture, initial weights, legal TRAIN current-frame manifest, batch order and exposure; policy inputs would remain real camera history, own speed and navigation. This is a hypothesis, not a demonstrated fix. Reuse legal TRAIN predecessor frames only, verify same-episode consecutive frame IDs, never optimize on these usedDEV trajectories. Keep original longitudinal control identical in both learning arms. Freeze a single bounded budget before any training; require per-side offline DEV and then strict actual-control/visual-ablation gates before future testing. If chronology/provenance or balanced support is insufficient, stop rather than borrow DEV/test inputs. No such learning or follow-up simulation was executed here.

## Tests, budget, preservation and cleanup

- Python regression:180/180 passed, including4 new diagnostic tests. Julia policy/control contract:12/12 passed.
- Native audit:8 resets,8 ready,219 main steps,219 online model forwards,655 camera captures,212 preparation ticks. Exactly one offline batch replay; training0, optimizer steps0, heldout0.
- Peak accounted stage evidence+container writable layer+log reserve: 164990806bytes (under256MiB). The container writable layer was removed on cleanup. Actual retained evidence size and final free space are recorded in the root delivery report.
- All4 protected model hashes and7 older worktree states unchanged;582 prior deliverable hashes verified.
- Native cleanup:actors_remaining0, settings_restored=true, weather_restored=true. Owned container stop exit0 and absence read back; task ports25200/25201 have no listeners. Other containers/processes untouched.
- No push, upload, model replacement, new downloads, paid resource, security/global dependency change or execution/permission blocker.

## Reproduction and evidence

See [frozen protocol and commands](CARLA_SPEED_CONTROL.md). Local evidence root: `/home/ubuntu/Documents/Codex/2026-10-21/task-3/carla-speed-control-evidence/run-v1`. Files: `protocol.json`, `contract.json`/hash, `catalog.json`, `paths.toml`, source snapshots, `collection/trace.csv`, all rawBGRA/RGB and actualmodel input tensors, ready/preparation/native state ledgers, `native-analysis.json`, `speed-analysis.json`, `speed-errors.csv`, `secondary-description.json`, `replay/proof.toml`, budget/outcome and owned-runtime cleanup. The data, model and raw images remain local and are not committed/uploaded.
