# Upgrade rounds: robust geometry and public contracts

This ledger records independently reviewable increments across the juliafun
upgrade batches.  Geometry stays in the ordinary floating-point type on the
normal path and widens only when representable inputs would otherwise overflow
or underflow an intermediate calculation.

## Batch A — bicycle contracts (rounds 1–20)

1. **Dimension normalization.** Public constraint constructors accept bounded
   integer dimensions, reject `Bool`, negative, and platform-overflow values,
   and store `Int` dimensions.
2. **Index normalization.** Custom state indices are range-checked before their
   `Int` conversion, preventing oversized integers from raising incidental
   conversion errors.
3. **Coefficient type contract.** Constraint arrays require concrete,
   non-Boolean real element types and promote through one floating storage type.
4. **Parametric type contract.** Every custom constraint restricts its storage
   parameter to a concrete `AbstractFloat`; normal `BigFloat` use remains valid.
5. **Post-conversion validation.** Ellipse and circle vectors are converted to
   their stored type before finite/positive gates, closing explicit parametric
   constructor bypasses.
6. **Scalar storage validation.** Offsets and distances accept finite `Real`
   inputs, reject booleans, and are rechecked after `Float64` conversion.
7. **Nonempty constraint families.** Zero-output ellipse, circle, line, and
   linear constraints fail at construction instead of entering a solver.
8. **Robust segment length.** Segment length uses `hypot` normally and a rare
   `BigFloat` fallback when finite endpoint subtraction overflows.
9. **Canonical segment metadata.** User-provided length columns must remain
   finite, positive, and geometrically consistent after storage conversion.
10. **Scaled signed distance.** Line constraints divide direction by length
    before cross products, avoiding avoidable numerator overflow.
11. **Scaled projection.** Point-to-segment projection works in a normalized
    frame rather than directly squaring potentially extreme deltas.
12. **Bounded wide exceptional path.** Overflow and nonzero-underflow in
    projection or squared distance trigger adaptive-precision `BigFloat`
    recomputation from the original inputs, capped at 16,384 bits to prevent
    adversarial bit-complexity amplification.
13. **Precision-preserving geometry output.** The sampler promotes its
    five-column segment representation only when needed and explicitly carries
    the bounded adaptive precision through states, offsets, selected endpoints,
    and lengths instead of silently falling back to the default 256 bits.
14. **Path resource budget.** Sampled paths are capped at one million points,
    validate finite, non-Boolean coordinates, and participate in an overflow-
    safe total distance-evaluation budget before quadratic work.
15. **Trajectory resource budget.** Segment sampling caps trajectory states,
    preallocates output for sized iterators, and incrementally enforces the same
    total work budget for unsized iterators.
16. **Model parameter contract.** Bicycle references are explicit symbols and
    wheelbase parameters reject booleans and nonfinite post-conversion values.
17. **Solver storage contract.** Initial/goal states, warm states, and controls
    are normalized to finite `Float64` static vectors before solver APIs see
    them.
18. **Horizon and time budget.** Problem and constraint creation reject boolean,
    oversized, or nonfinite horizons/times before allocation.
19. **Constrained warm start.** `constrained=true` requires a complete finite
    state trajectory, making the geometry-dependent mode explicit.
20. **Effective constrained mode.** The constrained preset now installs its
    state/control bound constraint, with the heading lower bound corrected from
    `Inf` to the intended unbounded `-Inf`.

## Batch B — module extractions (rounds 21–28)

21. **A* longitudinal search module.** Former Pluto notebook extracted to
    `astar/astar_final.jl` (`JuliaFunAStar`). Fixed `Node`
    equality-via-hash and missing acceleration in the hash; lattice open/closed
    sets use `SearchKey`; `SearchLimits` validates discretization; `search_path`
    is side-effect free with an expansion budget.
22. **Sinusoidal time embedding module.** Former Pluto demo extracted to
    `embedding/embedding_final.jl` (`JuliaFunEmbedding`). Fixed
    `emb_dim=2` divide-by-zero; require even `emb_dim`; vector/(1,N) APIs.
23. **Diffusion pure kernels (slice 1).** `diffusion/diffusion_final.jl`
    (`JuliaFunDiffusion`) — RF interpolate / target / smoothness / Euler
    without Flux/CUDA/Plots. Closed unreachable `λ_smooth` after early return.
24. **Diffusion Flux-free vector field.** `DenseLayer` + conditioned
    `FlowVectorField` MLP for end-to-end tests without Flux/CUDA.
25. **TOTG SOTA leap (traj).** Closed-form rest-to-rest; Ruckig geometric
    `SyncPhase`; TopiCo interception; order reduction via `J=±Inf`; blocked-
    horizon sync; `stress_random_totg`. See `traj/OPTIMIZATION_REPORT.md`.
26. **TOTG SOTA hardening + RF train step.** Traj: multi-start Newton,
    rest-bridge recovery, stress ≥98%. Diffusion: `rf_train_step!` manual
    backprop SGD.
27. **Diffusion `rf_train!` + module test harness.** Early-stop trainer;
    root `run_module_tests.jl` for astar/embedding/diffusion.
28. **A* path timeseries export.** `path_timeseries(path)` → `(t,s,v,a,j)`.

## Batch C — deepen & harden (rounds 29–37)

29. **Ledger hygiene.** Deduplicated Batch B numbering; opened Batch C.
30. **Positional embedding.** `positional_embedding(seq_len, emb_dim)` for
    absolute Transformer positions on the shared frequency schedule.
31. **A* goal modes.** `GoalHorizon` / `GoalDistance` / `GoalExact` via
    `reach_goal` / `search_path(; goal_mode=…)`.
32. **Notebook λ_smooth live.** Removed the early `return loss_flow` in
    `diffusion/rectified_flow_gpu.jl` so smoothness actually trains.
33. **Bicycle front overhang.** `front_overhang(model) = L - lr` helper + test.
34. **Traj endpoint error.** `endpoint_error(tr, sf)` reports `|Δp|,|Δv|,|Δa|`.
35. **Transformer sampling decode.** `greedy_decode(; temperature, top_k)` for
    non-greedy next-token sampling (temperature `0` keeps argmax).
36. **RL finite returns.** `discounted_returns` rejects non-finite rewards.
37. **Module harness includes traj.** `run_module_tests.jl` also runs
    `traj/traj_final_test.jl`.

## Batch D — continuous deepen (rounds 38+)

38. **Diffusion Heun sampler.** `integrate_field` / `heun_integrate_field`
    (trapezoidal predictor–corrector) alongside Euler; linear-in-time field
    regression proves lower truncation error than Euler at the same `K`.
39. **Harness covers rl/dl/exp.** `run_module_tests.jl` also runs
    `rl_final_test`, `transformer_final_test`, and `exp_final_test` (CPU Flux/Lux).
40. **Transformer nucleus sampling.** `greedy_decode(; top_p)` +
    `_sample_logits` apply temperature → top-k → top-p (aligned with
    `exp_final.sample_token`); regression keeps only the nucleus mass prefix.
41. **Bicycle geometry accessors.** `wheelbase` / `rear_to_cg` / `front_to_cg`
    and `sideslip_angle(model, δ)`; zero-steer cross-ref kinematics agree.
42. **Traj peak / limit audit.** `peak_states(tr)` and `within_limits(tr, lim)`
    report knot extrema and commanded-jerk box compliance (incl. Inf jerk).
43. **A* path metrics.** `path_metrics(path)` reports `Δt` / `Δs`, peak
    `|v|/|a|/|j|`, and mean speed (empty-path zero defaults).
44. **Relative positional embedding.** `relative_positional_embedding(seq_len,
    emb_dim)` encodes offsets `-(L-1)…+(L-1)` on the shared frequency schedule
    (sin odd / cos even about zero).
45. **GAE truncation + explained variance.** `generalized_advantages(;
    truncated)` bootstraps on time-limits but cuts eligibility; `explained_variance`
    reports critic fit (`1 - Var(resid)/Var(y)`).
46. **E2E Heun posterior sampler.** `sample_posterior(; method=:euler|:heun)` /
    `sample_posterior_heun` (aligned with diffusion `integrate_field`); Euler
    wrapper kept for callers.
47. **Diffusion Adam trainer.** Flux-free `RFAdam` / `init_adam` wired into
    `rf_train_step!` / `rf_train!` (`opt=…`); SGD remains the default.
48. **Warmup–cosine LR schedule.** `warmup_cosine_schedule` in `exp_final`
    (linear warmup then cosine decay) for classification / generative trainers.
49. **Traj limit margins.** `limit_margins(tr, lim)` reports signed headroom to
    each V/A/J box face (Inf jerk → Inf margin).
50. **Transformer perplexity.** `sequence_perplexity` = `exp(sequence_crossentropy)`
    with the same pad / label-smoothing contract as the training loss.
51. **Bicycle curvature helpers.** `path_curvature` / `turning_radius` for
    `:rear` / `:cg` / `:front` references (`κ = ω/v`; straight → `±Inf` radius).
52. **RF notebook guard + EMA.** CPU/GPU `rectified_flow_*.jl` no longer train
    on load (`RUN_RF_MAIN`); Flux-free `copy_flow_field` / `polyak_update!`.
53. **Exp Pkg hygiene + top-k.** Rainbow notebook drops `Pkg.activate`/`Pkg.add`;
    `top_k_accuracy` for classification metrics.
54. **RL TD residuals.** Exported `td_errors(Q, a, target)`; `dqn_loss` reuses it
    (finite-target gate for PER priority pipelines).
55. **A* path validators.** `path_within_limits` / `path_time_consistent` audit
    reconstructed paths against the search box and `t_step` cadence.
56. **Embedding GELU.** Flux/NNlib-free `gelu` (tanh approx) alongside swish/relu
    for Transformer-style FFN demos.
57. **Traj phase boundaries.** Public `phase_boundaries(profile)` returns cumulative
    knot times `[0…T]` (promoted from the plot-test helper).
58. **Transformer param count + repetition penalty.** `parameter_count` and
    `greedy_decode(; repetition_penalty)` (HF-style shrink/amplify).
59. **E2E traj metrics + Heun pipeline.** `trajectory_path_length` /
    `trajectory_metrics` audit xy paths; `E2EPipeline` inference accepts
    `method=:euler|:heun` (was Euler-only).
60. **Midpoint RF integrator.** Diffusion `midpoint_integrate_field` /
    `integrate_field(; method=:midpoint)` and exp `integrate_flow` RK2
    midpoint (aligned; exact on linear-in-time fields like Heun).
61. **A* kinematics validator.** `path_kinematics_consistent` checks
    reconstructed paths against the constant-acceleration neighbor model
    (`v′/s′/j′` vs `lim.t_step`).
62. **Bicycle yaw rate.** `yaw_rate(model, v, δ) = v·κ(δ)` matches the
    heading channel of `RobotDynamics.dynamics`.
63. **E2E midpoint posterior.** `sample_posterior(; method=:midpoint)` /
    `sample_posterior_midpoint` (RK2), aligned with diffusion/exp integrators;
    `E2EPipeline` already forwards `method`.
64. **Transformer min-p sampling.** `greedy_decode(; min_p)` /
    `_sample_logits(; min_p)` keep tokens with `p ≥ min_p·max(p)` after
    temperature / top-k / top-p.
65. **RL PPO diagnostics.** Exported `approximate_kl` /
    `policy_clip_fraction`; `ppo_loss` reuses them for early-stop metrics.
66. **Embedding Mish + SiLU.** `mish` (`x·tanh(softplus(x))`) and `silu`
    alias for `swish` in the Flux/NNlib-free activation kit.
67. **Traj jerk impulse audit.** `signed_jerk_impulse` / `abs_jerk_impulse`
    on profiles (`Σ jΔt` / `Σ|j|Δt`); `endpoint_within_tol` for goal checks.
68. **Bicycle steer↔curvature inverse.** `steer_for_curvature(model, κ)` for
    `:rear` / `:front` / `:cg` (closed form; unreachable κ raises).
69. **Exp min-p sampling.** `SamplingConfig.min_p` / `sample_token` keep
    tokens with `p ≥ min_p·max(p)` after top-k / top-p (aligned with DL).
70. **Diffusion eval + hard update.** `rf_eval_loss` (forward-only FM loss
    for EMA monitors); `hard_update!` = `polyak_update!(…, 1)`.
71. **A* path cost audit.** `path_edge_cost_sum` rebuilds `Σ edge_cost` along
    a reconstructed path (matches `SearchResult.g_cost` on success).
72. **Traj phase activity audit.** `active_phase_count` (nonzero-duration
    phases) and `coast_duration` (near-zero-jerk time).
73. **E2E ADE/FDE metrics.** `average_displacement_error` /
    `final_displacement_error` for `[2,T,B]` pred vs GT trajectories.
74. **Bicycle course angle.** `course_angle(model, θ, δ)` — velocity heading
    (`θ` / `θ+β` / `θ+δ` by ref) matching planar dynamics.
75. **RL exponential ε schedule.** `exponential_epsilon_schedule` —
    `ε = stop + (start−stop)·decay^step` alongside linear `epsilon_schedule`.
76. **Transformer frequency penalty.** `greedy_decode(; frequency_penalty)`
    subtracts `penalty·count(token)` from logits (OpenAI/HF-style).
77. **A* jerk comfort audit.** `path_jerk_sign_changes` counts consecutive
    nonzero jerk sign flips along a reconstructed path.
78. **Embedding softplus + LeakyReLU.** Exported `softplus` (stable branches)
    and `leaky_relu(; α)`; `mish` reuses `softplus`.
79. **Bicycle lateral accel.** `lateral_acceleration(model, v, δ) = v²·κ(δ)`
    centripetal acceleration in the path frame.
80. **Diffusion EMA in `rf_train!`.** Optional `ema` / `ema_τ` apply
    `polyak_update!` after each step for online target tracking.
81. **Traj jerk sign flips.** `jerk_sign_changes(profile)` counts nonzero
    jerk sign flips across active phases (aligned with A* comfort audit).
82. **E2E GRPO z-score.** `grpo_advantages(; mode=:zscore)` — per-scene
    rollout-axis standardize (zero mean).
83. **Exp mean reciprocal rank.** `mean_reciprocal_rank(logits, labels)` —
    ranking metric complementary to top-k accuracy.
84. **Bicycle steer from lateral accel.** `steer_for_lateral_acceleration`
    inverts `a_y = v²·κ` via `steer_for_curvature`.
85. **Transformer sequence exact match.** `sequence_exact_match` — fraction of
    batch sequences with all non-pad tokens correct (stricter than token acc).
86. **A* mean |j| metric.** `path_metrics` reports `mean_abs_j` alongside peaks
    (empty path → 0).
87. **E2E miss rate.** `miss_rate(pred, target; threshold)` — fraction of
    batch with FDE above threshold.
88. **RL n-step returns.** `n_step_returns` — finite-horizon returns with
    terminal cuts and optional scalar/vector bootstrap.
89. **Flow RK4 integrators.** Diffusion `integrate_field` / exp
    `integrate_flow` / e2e `sample_posterior` gain `:rk4` (+
    `rk4_integrate_field`, `sample_posterior_rk4`).
90. **Traj profile metrics.** `profile_metrics(pr)` — duration, abs jerk
    impulse, time-weighted `mean_abs_jerk`, coast, active phases, sign flips.
91. **A* accel comfort audit.** `path_accel_sign_changes` — nonzero
    acceleration sign flips (mirrors jerk comfort audit).
92. **E2E ADE miss rate.** `miss_rate(; metric=:fde|:ade)` — FDE (default)
    or ADE threshold miss fraction.
93. **Bicycle speed from a_y budget.** `max_speed_for_lateral_acceleration`
    — `v ≤ √(|a_y|/|κ|)` comfort speed bound (+Inf when straight).
94. **Transformer presence penalty.** `greedy_decode(; presence_penalty)`
    subtracts once per seen token (OpenAI/HF-style; count-independent).
95. **Embedding ELU.** Exported `elu(; α)` Clevert activation alongside
    softplus / LeakyReLU / GELU / Mish.
96. **Exp NDCG@k.** `ndcg_at_k(logits, labels; k)` — binary-relevance
    discounted gain complementary to MRR / top-k accuracy.
97. **RL importance ratio.** `importance_sampling_ratio` — per-sample
    `exp(new−old)` for PPO diagnostics (shared with KL / clip-frac).
98. **Diffusion logit-normal times.** `rf_sample_times` / `rf_batch_sample(;
    t_dist=:logit_normal)` — SD3-style mid-dense time sampling.
99. **Transformer token F1.** `token_f1` — padding-aware micro precision /
    recall / F1 complementary to token accuracy.
100. **A* mean |v|/|a| metrics.** `path_metrics` reports `mean_abs_v` /
     `mean_abs_a` alongside peaks and mean `|j|`.
101. **E2E along/cross-track error.** `along_track_error` /
     `cross_track_error` — mean |projection| onto GT tangent / left normal.
102. **Bicycle steer from yaw rate.** `steer_for_yaw_rate` inverts
     `ω = v·κ` via `steer_for_curvature`.
103. **Traj accel comfort audit.** `accel_sign_changes` on PVA knots /
     `TrajectoryResult` (mirrors A* `path_accel_sign_changes`).
104. **Embedding softsign.** Exported `softsign(x) = x/(1+|x|)` bounded
     smooth activation.
105. **Exp MAP@k.** `map_at_k(logits, labels; k)` — single-label average
     precision at cutoff complementary to NDCG / MRR.
106. **RL clipped importance ratio.** `clipped_importance_ratio` —
     `clamp(exp(new−old), 1−ε, 1+ε)` for PPO surrogates.
107. **Bicycle min radius from a_y.** `min_turning_radius_for_speed` —
     `R = v²/|a_y_max|` comfort radius bound (+Inf when budget is 0).
108. **Traj velocity sign flips.** `velocity_sign_changes` on PVA knots —
     direction-reversal audit (alongside accel / jerk).
109. **Embedding hardtanh.** Exported `hardtanh(; lo, hi)` clipped linear
     activation (default `[-1, 1]`).
110. **A* jerk impulse audit.** `path_signed_jerk_impulse` /
     `path_abs_jerk_impulse` on reconstructed paths (`Σ j′·Δt` / `Σ|j′|·Δt`;
     consistent paths match net `Δa`, aligned with traj round 67).
111. **A* path time span.** `path_time_span` reports `t_final − t_initial`
     on reconstructed paths (empty / singleton → `0`; complements
     `path_time_consistent`).
112. **A* RMS jerk metric.** `path_rms_jerk` reports
     `sqrt(Σ j′²·Δt / Σ Δt)` as a duration-weighted comfort scalar alongside
     peak and impulse audits.
113. **A* RMS acceleration metric.** `path_rms_accel` reports
     `sqrt(Σ a′²·Δt / Σ Δt)` alongside peak and RMS jerk comfort audits on
     reconstructed paths.
114. **A* RMS velocity metric.** `path_rms_velocity` reports
     `sqrt(Σ v′²·Δt / Σ Δt)` as a duration-weighted speed scalar alongside
     peak and mean speed audits on reconstructed paths.
115. **A* mean velocity metric.** `path_mean_velocity` reports
     `Σ v′·Δt / Σ Δt` as a duration-weighted mean speed scalar alongside RMS
     and peak speed audits on reconstructed paths.
116. **A* mean acceleration metric.** `path_mean_accel` reports
     `Σ a′·Δt / Σ Δt` as a duration-weighted mean acceleration scalar alongside
     RMS and peak acceleration audits on reconstructed paths.

`bicycle/bicycle_final_test.jl` (bicycle) on Julia 1.12:

```bash
julia --startup-file=no --compiled-modules=existing --project=. bicycle/bicycle_final_test.jl
julia --startup-file=no run_module_tests.jl
```

The `--compiled-modules=existing` workaround remains necessary because the
current upstream RobotDynamics/Altro versions emit Julia 1.12 precompile
compatibility failures; source loading and the headless suite still work.

## Batch E — numerical stability and regression reliability (2026-10-26)

117. **Core arithmetic before storage.** Waypoint evolution promotes integer
     operands before products and avoids explicitly squaring time. Ellipse
     coordinates use checked integer subtraction before conversion, preserving
     nearby large coordinates; gradients divide by semiaxes in stages and
     reorder the factor of two only when needed to avoid intermediate overflow.
     Nonfinite coordinates and angles fail at the public boundary.
118. **Activation and frequency contracts.** Integer activation inputs return
     floating-point values; Float16 softplus avoids a positive exponential,
     ELU uses `expm1`, and softsign handles infinite limits. Frequency bases
     must remain finite and greater than one in the requested output type.
119. **Singleton and complex normalization.** Feature normalization uses zero
     variance for one observation, promotes integer data, retains real epsilon
     for complex inputs, and rejects invalid data/epsilon before arithmetic.
     Floating-point input arrays are read without an extra conversion copy;
     returned arrays remain independent of their inputs.
120. **CARLA evidence validation.** Explicit exceptions replace runtime
     assertions in the baseline launcher, including optimized Python runs.
     Counts and boolean outcomes have strict types; weather readback requires
     complete finite numeric fields. Docker disk checks use the active daemon's
     data directory. Existing baseline configuration and checkpoints are not
     replaced by these engineering changes.
121. **Reliable offline matrix.** `scripts/check_all.py` discovers Julia, lists
     suites, validates selection before creating output, accepts bounded
     per-suite timeouts, and records failures atomically. Missing executables
     do not prevent later suites from running. Interruptions retain a terminal
     report; owned process groups are cleaned up even when a successful parent
     leaves a worker behind. Python regression tests exercise real timeout and
     signal handling, and run in CI on Python 3.10/3.12.
122. **Stable categorical sampling.** RL sampling scales weights before summing
     so that finite large floating-point or integer weights cannot overflow
     the total and bias all draws toward one outcome. A zero random variate
     cannot select a zero-weight category; fixed-seed tests compare large and
     ordinary weights against the same expected distribution.

Local verification used Julia 1.12.6 and Python 3.10.12: **2,923 Julia
assertions**, **249 CARLA Python tests**, and **12 regression-runner tests**
passed. The Julia counts are core 576, astar 244, embedding 106, diffusion 100,
traj 430, rl 124, dl 62, exp 118, bicycle 230, and full E2E 933. The core demo
and notebook inventory check also passed. Initial matrix failures from missing
local dependency manifests in astar/traj/rl/dl/exp were followed by offline
`Pkg.instantiate()` and passing targeted reruns; their original failure logs
were retained. Core, diffusion, and RL were rerun after their final fixes.
`git diff --check` passed. Remote CI, GPU execution, and live CARLA driving were
not part of this verification.

## Batch F — learning correctness and planner limits (2026-10-26)

123. **Continuous trajectory extrema.** Velocity limits and margins include
     acceleration-zero crossings inside constant-jerk phases. Knot-only checks
     can miss an overspeed excursion even when both endpoint velocities pass.
     Newton and rest-to-rest solver validation use these continuous peaks while
     preserving braking behavior. Jerk limits reject reversed-sign infinities.
124. **Exact A* expansion budget.** Search checks its budget before expanding
     another node, while still accepting a goal already reached at the budget
     boundary.
125. **Stable prioritized replay.** Replay probabilities and normalized
     importance weights are computed in log space. Priority updates validate
     every scalar index and converted value before writing any entry; invalid
     requests cannot leave a partial update.
126. **Replay sampling cost.** Each batch builds one CDF and uses binary search
     for its draws. A separate closure-capture fix removes boxing allocations
     in categorical sampling. The reproducible three-way comparison is in
     `benchmarks/replay.jl`; these are distinct performance contributions.
127. **Complete diffusion gradients.** The XY smoothness term now participates
     in manual backpropagation for both SGD and Adam. Central finite differences
     check all parameters against the full objective. Learning rates, noise
     scales, and Adam settings are checked after conversion to their stored
     numeric types as well as at the input boundary.
128. **Temperature-stable decoding.** Transformer and experimental token
     samplers center logits before temperature scaling, avoiding positive
     overflow that changes the sampled distribution. Transformer decoding
     retains small positive Float64 temperatures.
129. **Masked statistics.** Experimental masked means and normalization exclude
     unselected NaN/Inf values before arithmetic, reject invalid masks, and
     preserve zero gradients for unselected entries.
130. **CI module coverage.** The active-module job now covers all seven module
     environments: embedding, diffusion, astar, traj, rl, dl, and exp. Plotting
     tests run headlessly with one Julia/OpenBLAS thread.

Local Julia 1.12.6 validation passed **1,812 assertions** across the affected
modules and repository checks: core 577, astar 252, traj 452, diffusion 162,
rl 166, dl 68, exp 135. The core example, notebook inventory, benchmark smoke,
and workflow YAML/path checks passed. Masked-statistics gradients were also
checked against finite differences with an unselected NaN input. An additional
50-case general-trajectory comparison returned 28 feasible cases in both the
prior internal-check implementation and the updated one; all 28 passed endpoint
and continuous-limit checks. This is a correctness check, not a success-rate
improvement claim. Unchanged CARLA/E2E suites were not rerun in this batch.

Replay benchmark: 10,000 entries, batch 128, seed 42, one Julia thread, three
warmups, median of 20 measurements. All three implementations selected the same
fixed-seed indices; normalized weights agreed within `rtol=1e-6`.

| Implementation | Median ms | Allocated bytes |
| --- | ---: | ---: |
| Previous implementation with captured-variable boxing | 109.817 | 101,719,568 |
| Boxing removed, previous batch algorithm | 5.094 | 84,112 |
| Updated CDF batch algorithm | 0.274 | 326,576 |

Removing boxing and reusing a CDF are separate gains. The CDF version trades
more temporary storage than the unboxed scalar reference for faster batch
sampling. These local timings do not measure end-to-end training throughput.
Reproduce with `julia --startup-file=no --project=rl benchmarks/replay.jl`;
`--smoke` checks paths and matching outputs with a smaller workload.

## Batch G — safe updates and extreme-scale numerics (2026-10-26)

131. **Geometry at extreme scales.** Segment selection keeps a squared-distance
     fast path, with a normalized-direction/wider-key fallback when squaring
     overflows or underflows. Integer differences are formed safely before
     conversion. Direct endpoint distances preserve first-segment ties. Tests
     compare selection with a BigFloat reference across five coordinate scales.
     Output records widen when needed, and reject insufficient active BigFloat
     precision instead of silently collapsing distinct endpoints.
132. **Optimizer prevalidation.** Adam reset/training and Polyak updates validate
     every moment/weight/bias shape before any write; invalid EMA structure is
     rejected before training starts. Integer moment arrays and invalid mutable
     optimizer state are rejected before changing weights, moments, step, or RNG.
     Hard updates copy arrays directly, replacing old NaN/Inf values instead
     of propagating them through `0 * target + source`.
133. **Reuse Adam state on reset.** `init_adam!` reuses existing moment arrays
     rather than allocating a complete temporary optimizer to read its scalar
     settings. The bounded comparison is `benchmarks/adam_reset.jl`.
134. **Terminal-aware value targets.** DQN, discounted returns, and GAE mask
     unused bootstrap values before arithmetic; true termination and time-limit
     truncation retain different bootstrap/trace behavior. Active Double-DQN
     action scores are checked before argmax, and Float32 values/configuration
     are validated after conversion.
135. **Wide-range categorical projection.** C51 atom positions are computed in
     Float64 after power-of-two scaling, preserving valid very large and tiny
     supports. Large finite rewards can still be clipped to the support.
136. **Physical waiting and exact phase queries.** SyncWait rejects moving or
     drifting endpoints instead of claiming an invalid hold; multi-axis failure
     returns an invalid duration. `at_time` skips zero-duration phases, rejects
     NaN, and no longer integrates a phase past its end via a tolerance. Stable
     polynomial evaluation avoids `Inf*0` for long coasting times; sample spacing
     and synchronization targets must be finite.

Adam-reset microbenchmark: Julia 1.12.6, one thread, Float32 model with trajectory
dimension 256, condition dimension 8, hidden dimension 256, three hidden layers,
three warmups, median of 20 measurements. Final-code reset: **0.832 ms /
2,206,016 allocated bytes** for the previous algorithm; **0.029 ms / 448 bytes**
for reused state. Outputs matched. An earlier local run measured 0.592/0.058 ms;
timing varies, while the measured allocation reduction was unchanged.
This measures optimizer reset, not training throughput. Run
`julia --startup-file=no --project=diffusion benchmarks/adam_reset.jl`, or append
`--smoke` for a small path/output check. Geometry changes add numerical checks;
they are correctness improvements, not a general geometry speedup claim.

Final local validation passed **1,671 assertions**: core 597, traj 488, rl 230,
and diffusion 356. The core count includes repository-wide Julia syntax and
notebook metadata checks. The core example, notebook inventory, Adam-reset
smoke and final full-size benchmark also passed; `git diff --check` was clean.
Earlier failed exploratory geometry checks were corrected and rerun, including
shared-endpoint ties across scales. Unchanged E2E/CARLA/GPU paths were not rerun
in this batch.

## Batch H — silent wrong answers and planner throughput (2026-10-30)

Each correctness round below has a regression test that fails on the Batch G
baseline (`95b6c9a`) and passes now; the failure was reproduced, not inferred.

137. **Rounding at lattice boundaries.** A* successors that land on a bound
     through floating-point arithmetic are no longer pruned. Fifteen
     `t += 0.2` steps give `3.0000000000000004`, and the old `t_max + eps`
     slack rounded back to 3.0. As a result, `t_step=0.2, t_max=3` could
     never reach `GoalHorizon`. Braking onto `v_min = 0`, and jerks of exactly
     one grid step, were dropped the same way. Overshoot up to `sqrt(eps)`
     times the bound's scale is admitted and then clamped into the box.
     Interior states are unchanged bit for bit.
138. **A* key and heuristic consistency.** Search bins count time steps from
     `start.t`. The previous `round(t / t_step)` sent ties to even numbers,
     which merged two layers of an off-lattice start into one bin, so a
     waiting vehicle collided with its own closed parent (cost 7.435 instead
     of 4.0). A non-finite `goal.s` / `goal.t` now gives the heuristic the
     same `s_max` / `t_max` fallback as the goal test, instead of making
     every priority Inf or NaN.
139. **A* bookkeeping.** Each lattice bin gets a dense id on first sight.
     g-cost, parent, closed flag and heap position are stored in arrays, and
     an array heap repeats `PriorityQueue`'s sift order exactly. The neighbor
     buffer is reused. Paths, costs and counters are bit-identical (5 fixed
     scenarios in `benchmarks/astar_search.jl`, plus 400 randomized ones
     checked during development). The module no longer loads DataStructures.
140. **Mirrored Newton cases for negative moves.** The polarity −1 jerk program
     is mirrored, but its case residuals still pinned `a_max` / `a_min` /
     `v_max`. Only the no-saturation case could converge. With symmetric
     limits, the mirror image of a 6.27 s move took 7.80 s. On 800 random
     asymmetric-limit problems, valid solutions rose from 414 to 799 and no
     duration got longer. General stress success rose from 105/150 to
     150/150 (seed 7) and from 256/400 to 400/400 (seed 11). The test
     threshold rose from 65% to 99%.
141. **Timed solves no longer claim feasibility they lack.** `SyncPhase`
     scaled the phase times but not the jerks (`j ∝ s⁻³`), so a 10 m rest
     move stretched to 12 s ended at p = 33.75 while reporting
     `feasible=true`. It now preserves the path from rest and flags drift
     from a moving start. `SyncLimits` returned shorter profiles for targets
     inside a blocked duration interval (2.04 s for 2.21 s); it now accepts
     a candidate only if it lasts the target duration.
142. **Interception arrives with the waypoint.** Where the optimal duration
     jumps, the bisection returned a profile that reached the waypoint's t★
     position early. This happened in 551 of 1,652 random interceptions from
     a moving start, for example 0.77 s for t★ = 2.69 s. Such profiles are
     now stretched to t★, or no interception is reported. On 3,000 random
     cases, exact interceptions rose from 1,101 to 2,774 and wrong ones fell
     from 551 to 0. In 123 cases the stretch fails and no interception is
     reported; a later one may exist, which is a known limitation.
143. **Allocation-free Newton inner loop.** Residuals step the knots without
     allocating a `Profile`. The analytic Jacobian reads the pinned knots in
     a single propagation pass. The damped step reuses `getrf!`/`getrs!`
     buffers, the same LAPACK path that `\` takes. Phase times are
     bit-identical to the previous loop.
144. **Beam search and decode length.** `beam_search_decode` keeps the best
     finished hypothesis that was ever in the beam. Previously live beams
     could evict it and then decay below its score. Greedy and beam decoding
     accept `max_new_tokens == max_len`, because the decoder never sees more
     positions than a teacher-forced target. Each decoding step projects only
     the last decoder position onto the vocabulary.
145. **Padding-invariant token F1.** Predictions at padded target positions
     are no longer counted as false positives. One sample scored precision
     1.0 unpadded and 0.5 with two pad positions.
146. **Replay and C51 numerics (exp).** `c51_projection` accepted only 223 of
     1,200 valid supports such as `range(-20, 20; length=51)`: it used a
     fixed 1e-6 gap tolerance below one Float32 ulp. It now accepts all
     1,200 and rejects non-finite supports. `SumTree` descent clamps the
     leftover mass below the right child's sum, so rounded parent sums
     cannot walk into an empty leaf. `sample_categorical` adopts round 122's
     scaled, strict-threshold sampler.
147. **ACER policy gradient.** `acer_loss` differentiated through the
     truncated importance weight and the bias-correction coefficients. This
     multiplied the main term by `1 + log π(a)` and reversed the update for
     actions with π(a) < 1/e: with π(a) = 0.1 and a positive advantage, the
     gradient was +0.469 where it should be −0.36. These quantities are now
     constants, as in Wang et al.
148. **DDPG/Retrace targets and n-step truncation.** `ddpg_targets` broadcast
     rewards against a critic's `(1, batch)` output into a batch×batch
     matrix. Targets are now computed per transition, and terminal bootstrap
     values are masked before arithmetic (round 134's rule). `retrace_targets`
     and `NStepAccumulator` accept `truncated`, so a time-limit end keeps its
     bootstrap but never chains into the next episode.
149. **Embedding precision.** Integer positions are evaluated in at least
     Float64 and rounded to `T` once. Float16 previously merged positions
     above 2048 and overflowed above 65504. Swish, GELU and Mish return
     their −0 limit at −Inf instead of NaN. GELU uses
     `(1 + tanh u)/2 = σ(2u)`: Float32 `gelu(-6)` was exactly 0, and its
     worst grid error dropped from 8.4e6 to 124 eps. ReLU propagates NaN.
150. **Adam settings in the weight precision.** Diffusion Adam rejects ε or
     β values that round to 0 or 1 in a layer's element type. A default
     Float16 step previously wrote NaN weights. The check happens before any
     write.
151. **E2E trajectory metrics.** Along/cross-track errors keep the last
     nonzero ground-truth tangent across stationary points instead of world
     `+x`, so stopping vehicles give rotation-invariant splits. `miss_rate`
     counts NaN errors as misses. GRPO `:zscore` shifts by the group minimum
     before standardizing, so constant groups give exactly zero instead of
     up to ±1 from Float32 mean rounding.
152. **CI cost.** Julia depots and pip downloads are cached, a newer push
     cancels a superseded run on the same ref, and every job has a timeout.
     The workflow token stays read-only.

Benchmarks were re-measured after all audits finished, on an otherwise idle
4-core machine: Julia 1.12.6, one Julia/BLAS thread, medians. Each script keeps
the previous implementation as an in-file reference and checks that outputs
match before timing. `--smoke` runs the same checks with a small workload.

| Benchmark | Workload | Previous | Current | Output check |
| --- | --- | ---: | ---: | --- |
| `astar_search.jl` | cruise horizon, 4,663 expansions | 12.6 ms / 11.7 MB | 3.9 ms / 2.8 MB | paths, costs, counters bit-identical |
| `astar_search.jl` | budget failure, 80,000 expansions | 465.8 ms / 152.8 MB | 93.9 ms / 29.6 MB | as above |
| `astar_search.jl` | three short scenarios (152–762 expansions) | 0.37–2.53 ms | 0.12–0.71 ms | as above |
| `totg.jl` | 40 problems × 80 Newton starts | 23.2 ms / 49.1 MB | 15.4 ms / 6.8 MB | phase times bit-identical |
| `transformer.jl` | greedy decode of 48 tokens, vocab 16k | 1036 ms / 288 MB | 690 ms / 213 MB | tokens equal; logits within 6e-7 |

These measure the changed kernels, not end-to-end training or planning
throughput. The A* gain comes from bookkeeping, so the expanded-node counts are
unchanged.

**Validation.** Local validation ran on Julia 1.12.6 and Python 3.13. One full
`scripts/check_all.py` matrix covered every suite. The full E2E suite exceeded
the default 900 s per-suite limit on this machine, so it was rerun alone with
`--timeout 3600`; it passed with no failures before or after the cutoff.

All suites pass with no failures or errors. Julia assertions rose from 3,395
to 3,789:

| Suite | Before | After |
| --- | ---: | ---: |
| core | 597 | 600 |
| astar | 252 | 336 |
| embedding | 106 | 191 |
| diffusion | 356 | 365 |
| traj | 488 | 609 |
| rl | 230 | 254 |
| dl | 68 | 81 |
| exp | 135 | 151 |
| bicycle | 230 | 230 |
| full E2E | 933 | 972 |

The 249 CARLA Python tests, 12 regression-runner tests, core example and
notebook inventory also passed, and `git diff --check` was clean.

For every new correctness test, I ran the new test file against the `95b6c9a`
module and confirmed that it fails there. On traj, 27 assertions failed, plus
one expected error from a test that calls the new residual signature. On E2E,
26 assertions failed.

A few PNGs re-render with a handful of different pixel bytes on every run,
including from the old code. They were restored, so plots are unchanged.
Remote CI, GPU execution and live CARLA driving were not part of this batch.
