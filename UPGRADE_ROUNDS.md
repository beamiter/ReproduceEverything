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

## Batch I — trajectory feasibility and offline coverage (2026-12-12)

153. **Rest moves and phase timing.** Independent acceleration and braking
     ramps remove an arbitrary 10 s plateau cap. Very short jerk pulses
     survive profile concatenation and timed synchronization. Zero-duration
     rest moves can hold for a requested phase duration. Typed `Limits` and
     `Profile` constructors enforce the same input checks as mixed inputs.
154. **Jerk-only stops.** A moment-based duration solve covers switches that
     keep acceleration on one side of zero. A 0.9 s stop used to take 1.837 s
     via the bridge. Endpoint and continuous limit checks gate this fast path.
155. **Moving targets.** A relative-frame solve with world-frame verification
     recovered 209 constant-velocity and 2,790 accelerating targets missed by
     `c7618e3` in the new [6,000-case audit](benchmarks/intercept.jl).
     The [trajectory report](traj/OPTIMIZATION_REPORT.md) explains the
     reference times, limits and remaining numerical search limitations.
156. **TOPICO.** Phase synchronization uses directional speed bounds and a
     shared numeric type. Each axis samples the same timestamps, including
     every phase boundary. Moving waypoints return world coordinates across
     segments. Unreachable segments invalidate subsequent arrival times.
     Short axes cannot coast beyond their velocity limits while other axes finish.
157. **Longitudinal A*.** Start validation precedes goal checks and callbacks.
     Search and path audits reject an interior position below `s_min`.
     Boundary tolerances depend on the local operation and the relevant bound.
158. **Advantage normalization.** Midpoint subtraction and scaling preserve
     differences at large offsets, avoid overflow in the variance and give
     zero for constant advantages. Non-finite inputs raise an error.
159. **Parallel ankle.** The forward solve checks the last permitted Newton
     update. A zero iteration budget checks the supplied seed. Invalid
     tolerances are rejected before closure checks.
160. **Offline regression.** The matrix adds interception, ankle, ankle
     notebook execution, DesktopVisual, WaterLily and the no-consumer
     lifecycle. The chosen Julia executable reaches Python child processes.
     The runner respects the caller's depot and isolates generated plots in
     each report. SDK tests bound the wait for their own fixture process.

**Local validation.** All 20 suites passed across targeted runs with Julia
1.12.6 and Python 3.10.12. The first bicycle run lacked its pinned packages.
All 230 bicycle assertions passed after instantiating the locked environment,
first in an isolated depot and then in the default Julia depot. No project or
manifest changes were required. The new motion test file produced 113 failed
assertions and one mixed-precision method error on `c7618e3`. The current
solver passes all 251 assertions, including checks conditional on successful
interception.

| Suite | Passed |
| --- | ---: |
| Core, including repository syntax | 637 |
| A* | 367 |
| Embedding | 191 |
| Diffusion | 365 |
| Trajectory | 862 |
| RL | 266 |
| DL | 81 |
| Exp | 151 |
| Bicycle | 230 |
| Full E2E | 972 |
| Parallel ankle | 517 |
| DesktopVisual | 99 |
| WaterLily | 3,133 |
| Python CARLA helpers | 249 |
| Python runner | 16 |
| Python no-consumer lifecycle | 1 |

The remaining four entries ran the interception audit, ankle notebook,
core example and notebook inventory. Fresh output directories contained
17 A* and 18 trajectory plots. A* search and Newton benchmark smoke checks
matched their reference results. Remote Actions, GPU execution, live CARLA
and hardware tests were outside this local validation.

## Batch J — timed motion and training correctness (2026-12-12)

161. **Moving boundary states.** The jerk-only solver searches over the width
     of an inner pulse, including roots near zero, and checks the reconstructed
     profile. A separate fixed-duration solver searches over the permitted
     jerk scale. In the first 120 seeded motions, the Batch I base solve
     exceeded 35 known feasible durations and the timed solve missed 66 more.
     All 120 now pass. The full [timing audit](benchmarks/timed_trajectory.jl)
     covers 3,000 fixed durations and 5,000 switching cases.
162. **Independent axis controls.** TOPICO now reads each axis × waypoint
     flag independently. A waiting axis no longer forces a second axis with
     nonzero terminal velocity to wait. Independent axes can finish early.
     Their zero-jerk continuation must remain inside the speed box.
163. **Recovery and fallback.** Initial-state checks use the forward braking
     envelope. Backward checks apply to terminal states. The brake computes
     a bounded acceleration plateau if needed. Of 10,000 generated states,
     7,352 previously failed to recover and 54 already viable states received
     an unnecessary command. Both counts are now zero. A bridge with separate
     stopping positions recovered the last three misses in an independent
     10,000-case asymmetric-limit experiment.
164. **Timing and limit invariants.** A one-sided infinite jerk limit keeps
     the opposite cap. Identical moving states allow zero duration. Duration
     snapping checks reconstructed ticks so rounding cannot add a full cycle
     to a grid point. Phase-stretch position checks use displacement instead
     of the absolute coordinate.
165. **Transformer masks.** Fully blocked Boolean attention queries receive
     no value contribution or value gradient. The output projection retains
     its bias. Additive numeric masks keep their existing meaning.
166. **Flow training.** Dense tanh layers now use the derivative of tanh.
     The previous hand-written backward pass used the swish derivative,
     reversing one measured bias gradient. Unsupported activation functions
     remain available for inference and fail before any training update.
167. **GAE and masked normalization.** Terminals suppress bootstrap and the
     trace. Time truncation keeps the final observation's bootstrap and cuts
     the trace. Invalid padding stays zero. Direct return targets preserve
     a small reward next to a large critic value. Scaled deviations avoid
     spurious advantages and overflow in the weighted variance.
168. **Parallel offline regression.** The runner accepts `--jobs N` with
     serial execution by default. Parallel jobs have separate deadlines,
     ordered reports and bounded cleanup. Regression cases cover concurrent
     starts, overlapping timeouts, launch failures during active work,
     interruption during cleanup and cancellation of multiple process groups.

The [trajectory report](traj/OPTIMIZATION_REPORT.md) records sample generation,
remaining limitations and a runnable multi-axis example. The workflow now
runs both motion audits. The [DL](dl/OPTIMIZATION_REPORT.md),
[diffusion](diffusion/OPTIMIZATION_REPORT.md) and [experiment](exp/OPTIMIZATION_REPORT.md)
reports describe the training regressions and numerical checks.

**Local validation.** Julia 1.12.6 and Python 3.10.12 completed the 21-suite
offline matrix with `--jobs 6 --timeout 3600`. Further changes to the trajectory
solver, attention weights, advantage calculations and runner were checked with
a separate eight-suite run using `--jobs 5`. The final serial and parallel
motion audit logs matched byte for byte. The full E2E suite passed 972 checks.
No live CARLA, hardware, GPU training or remote Actions runs were performed.

| Suite | Batch I | Latest local result |
| --- | ---: | ---: |
| Core and repository syntax | 637 | 641 |
| Trajectory, including 5,160 brake checks | 862 | 6,189 |
| Transformer | 81 | 92 |
| Diffusion | 365 | 375 |
| Experiments | 151 | 206 |
| Offline runner | 16 | 25 |

The Newton, Adam reset and Transformer smoke benchmarks also passed their
output comparisons. These smoke runs serve as consistency checks only.

## Batch K — incremental inference and continuous gap checks (2026-12-12)

169. **Incremental Transformer inference.** Decoder layers cache source
     keys and values once. The self-attention cache accepts one token or
     a chunk with the correct position offset and causal mask. Target buffers
     are private to each live beam. Siblings share the encoder projections
     and reuse slots from pruned hypotheses. A projection-width regression
     checks that previously decoded targets are not projected again.
170. **Decode compatibility.** Both public decoders accept `use_cache=false`.
     Greedy sampling accepts an independent RNG. Empty token vectors are
     rejected consistently and impossible continuations can no longer produce
     a forbidden padding token. A synthetic CPU copy task uses 48 training
     strings and 16 disjoint held-out strings. After 300 updates the two
     decoding paths agree for all 16. Seven strings are correct in full.
171. **Inference benchmark.** On the [documented workload](dl/OPTIMIZATION_REPORT.md),
     the cached greedy and beam calls were 2.28× and 1.57× as fast as their
     full-prefix counterparts. A small comparison is part of the DL workflow.
     The offline matrix adds `transformer_copy`.
172. **Continuous longitudinal gaps.** An optional search callback checks
     the edge between adjacent A* nodes. In one constant-acceleration case,
     both sampled gaps were 0.2, but the interior gap was −0.05. Checking the
     edge chose a different successor with minimum gap 1/30. The same test
     is available for completed paths. It covers projected longitudinal
     motion only. Severe cancellation uses a rational arithmetic fallback.
173. **Bicycle constraint accuracy.** Both ellipse variants translate to
     local coordinates before rotation. Their analytic gradients divide by
     each semiaxis in stages. This recovered finite derivatives at scales of
     1e-200 and 1e200. Of 32 new assertions, 27 failed on the prior callbacks.

**Local validation.** The affected suites passed with Julia 1.12.6 and
Python 3.10.12. There were 417 DL assertions, 660 A* assertions, 262 bicycle
assertions, 644 core checks and 25 runner tests. The copy example, repository
inventory, core example, A* smoke comparison and both Transformer benchmark
sizes passed. This batch used targeted CPU runs. The earlier Batch J full
matrix is recorded separately.

## Batch L — multi-source inference and trajectory diagnostics (2026-12-12)

174. **Batched incremental decoding.** The cache accepts several source
     columns and matrix chunks. `greedy_decode_batch` runs the encoder once,
     removes completed sources from future decoder steps and restores
     outputs in the original order. Independent sampling RNGs remain paired
     with their source. A controlled EOS fixture verifies projected widths
     of 5, 4, 3, 1 and 1 over five steps.
175. **Throughput.** The [batch benchmark](benchmarks/batch_decode.jl)
     compares eight independent calls and one batched call with the same KV
     caching enabled. For 24 generated tokens per source on one CPU thread,
     medians over ten alternating trials were 716.32 ms and 166.99 ms.
     Generated sequences matched and maximum absolute logit difference was
     below 6.56e-7. These measurements apply to the documented workload.
176. **Controlled copy study.** The default position gain remains 1.
     Validation selected a gain of 2 from two fixed candidates. On 125
     separate length-four strings, mean exact accuracy over two paired seeds
     improved from 82% to 100%. The [study report](examples/TRANSFORMER_COPY_STUDY.md)
     records the split, budgets, both seeds and all four runs. Replaying the
     frozen settings with the public configuration matched all twelve metric
     rows. Batched, cached singleton and full-prefix generation agreed on
     500 final-test predictions. The separate length-three example retained
     its original split and 7/16 exact result.
177. **Multi-axis evaluation.** Shape and command checks precede integration.
     Common floating types preserve fractional and mixed-precision motion.
     Absolute phase-boundary comparisons avoid applying part of a short
     pulse at a previous knot. The endpoint includes the final pulse even
     when it cannot advance the accumulated clock. Sampling integrates each
     position from its phase origin to keep knots consistent.
178. **Sampled parallel ankle analysis.** The [ankle example](ankle/examples/trajectory.jl)
     evaluates 51 poses and their velocity mappings. A failed frame resets
     the next inverse-kinematics seed. Per-frame diagnostics report violations
     and unavailable outputs. These checks do not certify motion between
     samples or performance on physical hardware.

**Local validation.** The 22-suite offline matrix passed with six concurrent
slots. The new implementation was then verified by a separate nine-suite
run with five slots. The most recent results include 650 core, 508 DL,
6,278 trajectory, 655 ankle and 972 E2E checks. The complete timed-motion
and interception audits passed. Summing each suite's latest test counts once
gives 14,530. Examples, inventory and the numerical audits run separately
from those counts. The two DL benchmark smoke commands and documentation
examples passed. No GPU run, remote workflow, live CARLA or hardware trial
was performed.

## Batch M — multi-source beams and constrained planning (2026-12-12)

179. **Batched beam search.** `beam_search_decode_batch` scores all live
     candidates in one decoder pass per step while pruning separately per
     source. Repeated parent slots and swaps use separate target buffers.
     Finished results survive eviction and an upper bound stops sources that
     cannot improve. Both single and multi-source paths accumulate scores in
     Float64. An independent comparison with the Batch L singleton decoder
     passed 8,245 assertions. The [benchmark](benchmarks/beam_decode.jl)
     matched every output sequence and measured 3.46× and 4.44× speedups
     in two local CPU runs.
180. **Exact motion authority.** Locked velocity or acceleration is handled
     analytically. Direction checks reject impossible displacement and speed
     changes. A reproducible false positive had a duration of about 2.4
     million seconds for a nonzero displacement with both speed and
     acceleration fixed at zero. The new solver rejects it before sampling.
181. **Small limits.** Forward ramps now admit unequal initial and final
     speed with zero boundary acceleration. Limiting internal numerical slack
     by the available speed or acceleration interval prevents false acceptance
     in very narrow boxes. Tests cover motion in both directions. The
     two-stop fallback plans its connector between nominal rest states and
     verifies the complete command from the original input.
182. **Reusable sampling.** `sample_trajectory` resamples a TOPICO plan
     without another solve. Both the single-axis sampler and shared-grid
     rollout can reject an oversized sample request before output allocation.
183. **Parallel ankle integration.** The [optional adapter](ankle/src/PlannedAnkle.jl)
     joins a pitch/roll plan to the ankle geometry and transmission analysis.
     The [example](ankle/examples/planned_trajectory.jl) covers 159 valid
     samples over three waypoints plus a separate failure at motor limits.
     Missing or invalid frames cannot count as a successful trajectory.
184. **Replay and DQN.** Discounted returns preserve small terms across
     cancellation. Accumulator flushes validate every output before changing
     the queue. Target construction, TD residuals, weighted Huber loss and
     optimizer updates use per-transition vector shapes for both column and
     row batches. The [RL report](rl/OPTIMIZATION_REPORT.md) includes
     precision limits, gradient checks and actual SGD update comparisons.

**Local validation.** Julia 1.12.6 and Python 3.10.12 completed the 23-suite
offline matrix. Subsequent changes were checked in separate motion and
learning runs. An intermediate motion run rejected three valid asymmetric
cases because minute velocity residuals at a stop were interpreted as
reverse motion. After correcting the bridge, the same 10,000-case audit
and all other motion checks passed without relaxing the tests.

| Suite | Latest local count |
| --- | ---: |
| Core, including repository syntax | 657 |
| Trajectory | 7,001 |
| Planned ankle integration | 761 |
| Parallel ankle | 655 |
| RL | 390 |
| Transformer | 899 |
| Full E2E | 972 |

Across the 23 suites the latest reported counts sum to 16,536, counting
each suite once. Source examples, independent trajectory audits, notebook
execution and inventory checks also passed. These are local CPU results.
Remote Actions, live CARLA, GPU training and physical hardware were not tested.

## Batch N — continuous position checks and ankle acceleration (2026-12-12)

185. **Projected positions.** The [trajectory module](traj/OPTIMIZATION_REPORT.md)
     computes global extrema for a single axis or a weighted combination of
     positions across waypoints. It considers the roots of projected velocity
     within each constant-jerk interval and includes independent continuations.
     A test with eight pulses shorter than the time resolution after a long
     coast would miss an excursion of 2 with a grid of rounded timestamps.
     Sweeping local phase lengths retains the motion. A separate 256-bit
     reference passed all 2,000 seeded cases.
186. **Continuous stop polygon.** The [ankle planner](ankle/README.md)
     checks the six linear faces of the measured polygon over the joint plan.
     In the roll reversal example all coarse samples pass, but the trajectory
     exceeds the stop by 0.00287 rad at 0.35 s. Both coarse and fine runs
     now report failure with the same continuous margin. Nonlinear linkage
     and motor checks still apply to the sampled frames only.
187. **Motor acceleration.** Twice differentiating the two rod equations
     gives per-frame accelerations on the selected inverse branch. Tests cover
     curvature at constant joint velocity, separate A/B rate and acceleration
     bounds, overflow and restarting after a rejected sample. An independent
     five-point inverse-kinematics check over 4,096 poses gave a maximum
     absolute discrepancy below 1.60e-9 rad/s².
188. **Trajectory throughput.** The linkage analysis reuses each frame's
     geometry and evaluates two diagonal constraint rows directly. Two
     [alternating comparisons](benchmarks/ankle.jl) with c3363cd on a single
     CPU thread gave 20.31× and 22.08× speedups for the original velocity
     analysis, with about 1.31 MB allocated per 4,096 frames instead of
     126.79 MB. These measurements cover smooth valid motion.

**Local checks.** The ten selected suites on Julia 1.12.6 and Python 3.10
passed, including 7,048 trajectory, 999 ankle and 917 planned ankle checks.
The trajectory and ankle documentation examples ran independently. The
offline matrix now includes a separate projected-position audit.

## Batch O — bounded motion and regression reports (2026-12-12)

189. **Active limits.** The [planner](traj/plateau.jl) constructs moves
     with one or two acceleration plateaus and moves with a speed plateau.
     A constant-sign acceleration example now takes 0.965 s, down from
     2.5265 s. The initial implementation amplified roundoff at a nearly
     zero acceleration cap. Recovering the hold time from the position
     equation also handles a zero cap. Interior limit checks and endpoint
     integration apply to each candidate.
190. **Multiple roots.** For the same boundary states, the first two
     jerk-only motions may exceed the acceleration limit while a third
     stays inside it. Later legal roots now compete with plateau solutions.
     The [audit](benchmarks/plateau_trajectory.jl) compares against known
     feasible commands. Two 1,024-case timing comparisons with c3363cd
     measured approximately 77× and 83× speedups on the matched subset.
     The [report](traj/OPTIMIZATION_REPORT.md) includes inputs, selection,
     numeric tolerances, exceptions in a separate boundary-state sweep,
     and the limits of the timing claim.
191. **Julia 1.10 compatibility.** On 1.10.12 the LAPACK wrapper creates
     its own pivot vector. On 1.12.6 the solver reuses its preallocated
     vector. The regression entry supports both the tuple and named
     test counts. CI now runs the standard-library-only planned ankle
     integration on both Julia versions.
192. **Counted regression results.** Final reports include test totals for
     successful Julia and Python suites. Audits and examples are listed
     independently. The [report reader](scripts/check_report.py) can combine
     archived runs using the latest selection for each suite. It reports
     missing counts and retains failed or interrupted retests. Reading the
     three archived Batch M reports reproduced the previous 16,536 total.

**Local checks.** The independent 800,000-case stress audit passed on Julia
1.10.12 and 1.12.6. The selected 11-suite runs on each version passed.
The Julia 1.12 trajectory suite passed 7,146 checks. The report reader
and offline runner passed all 31 Python tests. The remote workflows for
the preceding commit c3363cd completed successfully. Their results apply
to that commit only.

## Batch P — variable-length training and padding gradients (2026-12-12)

193. **Masking in the backward pass.** The [loss](dl/sequence_loss.jl)
     discards padded columns before normalization. A non-finite padding
     column had produced NaN gradients despite finite loss. Half-precision
     logits use a Float32 reduction. The optimizer checks gradients before
     updating, including a finite-loss fixture with an infinite derivative.
194. **Compact vocabulary projection.** The built-in Dense layer scores
     only active hidden columns during supervised training. The original
     public forward shape and custom projection behavior remain intact.
     The [benchmark](benchmarks/sequence_loss.jl) verifies every gradient
     before measuring. At 114 active targets out of 576 the two runs were
     2.80–3.26 times faster and allocated about 70 MB versus 161 MB.
     The unpadded workload showed no consistent speedup.
195. **Variable-length sequences.** The new
     [batch helper](dl/sequence_batch.jl) separates source and target token
     rules and lengths. A [paired study](examples/VARIABLE_COPY_STUDY.md)
     tested an explicit source marker with three initializations and 600
     Adam updates per model. Matched-length exact accuracy changed by one
     result in 1,110. Exact copying at a new length improved from 5.99% to
     22.72% on average. That still leaves most longer outputs incorrect.
     Cached and full-prefix decoding agreed on all 5,292 test generations.

**Local validation.** The preceding 25-suite CPU run passed, including all
972 E2E checks. Incorporating the subsequent motion and learning retests once
per suite gives 17,482 checks, including 1,178 Transformer tests. This is a
combined result. The six-arm study and timing observations are separate.

## Batch Q — trajectory evaluation and E2E training objectives (2026-12-12)

196. **Trajectory metrics.** [Masked errors](e2e/trajectory_metrics.jl)
     use only the observed frames, including the last valid endpoint.
     Integer coordinate deltas no longer wrap before conversion. Means use a
     wider accumulator, with a high-precision fallback for extreme differences.
     The multimodal report selects one entire trajectory for each metric and
     also reports the ADE of the FDE winner. A randomized independent check
     compares every mode across 150 masked examples.
197. **Flow objectives.** Vector, row and column weights now refer to the
     batch dimension. A two-example FPO loss changed from 20.5 to the correct
     0.5, with exactly zero velocity gradient on the ignored example.
     [GRPO normalization](e2e/flow_objectives.jl) scales within each rollout
     group to avoid overflow. A 256-bit reference over 5,000 Float32 and
     5,000 Float64 groups found absolute discrepancies below 6.4e-7 and
     1.26e-15 respectively for the three normalized modes.
198. **Experiment archives.** Twelve older entry points now record the
     versioned Julia 1.12 manifest when present. Offline tests compare bytes,
     handle the legacy layout and reject missing inputs or existing snapshots.
     No CARLA server, saved policy or historical experiment was changed.
199. **CI margin.** On c3363cd the E2E job used 1,496 of 1,500 seconds.
     The workflow now allows 35 minutes and defers precompilation to imports.
     The [E2E report](e2e/OPTIMIZATION_REPORT.md) records both orders of a
     local cold-cache comparison. The pinned dependencies remain unchanged.

**Local checks.** The integrated E2E suite passed all 1,900 checks. The
Python offline suite passed 252. The 31 runner and report tests passed
under both Python 3.10 and 3.12. Across 25 suites, combining the original
full matrix and the latest local retest for each suite gives 18,419 checks.
The new workflow configuration has been checked locally only.

## Batch R — rotary attention and longer sequences (2026-12-12)

200. **Rotary positions.** Optional per-head query and key rotations apply
     in encoder self-attention, decoder self-attention and cross-attention.
     The cache stores already rotated keys. Appends rotate only the new
     positions. Each stack reuses one fixed table. The default model keeps
     the previous sinusoidal encoding and trainable parameter count.
201. **Controlled extrapolation study.** Nine models shared their training
     order and matched all trainable arrays within each seed. Mean exact
     copying at unseen lengths 7 and 8 rose from 21.01% with additive
     positions to 38.37% with rotary-only positions. The combination reached
     34.79%. The [full results](examples/ROTARY_COPY_STUDY.md) include all
     seeds. Test generations matched across cached and full-prefix decoding
     in 19,899 comparisons. The task still exposes a large gap at length 8.

**Local checks.** The Transformer suite passed 1,310 checks. All six quick
inference comparisons (three scripts in two configurations), the original
copy example, repository syntax and inventory passed. An initial orthogonality
test compared the norm of 192 Float32 errors with a single-component budget.
The final check bounds both maximum component error and relative norm.

## Batch S — optional uniform-cost longitudinal search (2026-12-12)

202. **Minimum-cost search.** `search_path(...; optimal=true)` uses a
     uniform-cost queue and keys the exact floating state including incoming
     jerk. It keeps the original discrete actions, goal definitions and
     expansion budget. Default weighted search remains available with the
     same paths, costs and counters in the five existing benchmark cases.
203. **Termination.** Search results now distinguish a reached goal,
     exhausted queue, depleted budget, invalid initial state and initial
     predicate rejection. A zero time tolerance accepts an exact horizon.
     A floating step that cannot advance time cannot generate a successor.
204. **Independent enumeration.** [The audit](benchmarks/astar_optimal.jl)
     checks all legal action sequences in short scenarios. All 3,000 cases
     matched the reference with minimum-cost search. It found 130 solutions
     that the default search missed, plus 532 with lower costs. The sample
     deliberately varies grid resolution and heuristic inflation. Expansion
     count rose from 66,724 to 208,579. The 30,000-case stress runs passed
     on Julia 1.10.12 and 1.12.6.

**Local checks.** All 711 A* tests passed with the existing plots. The
independent enumeration is the 26th suite in the offline matrix.

## Batch T — partial endpoint motion and profile reuse (2026-12-12)

205. **First position arrival.** The [partial solver](traj/free_endpoint.jl)
     considers jerk switches, acceleration holds and speed faces for a free
     terminal velocity. A position-only request at an already matching
     in-box start now takes zero time. An in-box arrival before an inevitable
     future speed excursion can avoid a longer out-of-bounds recovery.
206. **Fixed-time arrival.** The [timed solver](traj/free_timed.jl)
     constructs opposite displacement profiles for the same duration and
     interpolates their commands. It checks the actual constrained endpoint
     and continuous derivative bounds after integration. A scaled endpoint
     tolerance rejects a tiny request at half the necessary time.
207. **Reuse checks.** [Validation](traj/profile_validation.jl) rejects
     mismatched bases, edited commands, stale knots and incompatible limits.
     A verified recovery prefix is still permitted. Endpoint errors omit
     unconstrained derivatives only if the achieved values are finite.
208. **Near-zero acceleration caps.** Multiple estimates of the same hold
     now compete on their speed and position residuals before the solver
     compares distinct moves by duration. On the 1.10.12 stress inputs
     the largest endpoint error dropped from 1.87e-8 to below 6.32e-14.

**Local checks.** A fresh clone with the cumulative Batch S patch passed
all 26 suites and 18,607 counted tests after offline instantiation. Adding
the [partial-motion audit](benchmarks/free_endpoint.jl) and replacing the
retested suites yields 27 suites with 18,922 checks, including 7,455 in
trajectory planning. Each Julia version passed 1,000,000 partial-motion
cases at both the returned and witness duration plus 10,000 reuse checks.

## Batch U — policy batches and deterministic control (2026-12-12)

209. **Policy objectives.** Scalar observations now align before batch
     arithmetic. PPO and GRPO clip the applicable log-ratio tail before
     exponentiation. Tests cover saturated gradients, cancellation of DPO
     margins, small KL terms, masked logits and the large-value critic.
210. **DQN and C51.** Singleton transitions keep a feature column. Unused
     next states do not enter either network. The C51 projection uses actual
     neighboring atoms and preserves identity on 21-, 51-, 101- and 501-atom
     Float32 and Float64 supports.
211. **State updates.** Tabular transitions and Q values check their
     arithmetic before mutation. DQN rejects non-finite gradients. Target
     synchronization stages all writes before modifying the live arrays.
212. **Enumerated training task.** The [GridWorld example](examples/gridworld_dqn.jl)
     checks every transition of a 4×4 domain. Tabular Q-learning, linear
     Double DQN and all three dueling network seeds attained a shortest path
     from all 14 nonterminal starts. The [RL report](rl/OPTIMIZATION_REPORT.md)
     also gives their Q-value errors. These are in-sample measurements.

**Local checks.** All 642 RL tests passed. The first 82 new policy tests
failed 49 assertions on the old implementation. A subsequent single-sample
gradient check exposed a missing batch dimension, corrected before the final
run. The updated local 28-suite selection, counting each suite once after
retests, passed 19,178 checks.

## Batch V — shared rollout calculations (2026-12-12)

213. **Time-major GAE.** The two learning modules now share a recurrence
     for vectors and matrices of independent rollouts. Terminal, truncated
     and padded rows retain distinct bootstrap semantics. Targets and
     critic values are carried separately to prevent a large baseline
     from erasing a small return.
214. **Masked policy objectives.** The Lux experiment path applies its
     mask before the softmax, log-ratio operations and critic residuals.
     The previous objective could be finite while its padded gradient was
     NaN. Both modules use the same scalar clipping, entropy terms and
     categorical projection, preserving their separate public signatures.
215. **Cross-check.** The [independent audit](benchmarks/rollout_consistency.jl)
     compared 4,000 GAE cases with a 256-bit recursion, 2,000 C51 batches
     with mass and expectation identities, and 50 policy batches with valid
     columns explicitly gathered. Masked and compact gradients agreed to
     within 5.56e-17, and directional finite differences passed.

**Local checks.** Both module suites passed, including 658 RL and 233
experiment checks. The offline matrix now runs 29 suites. Combining the
Batch S clean run and the subsequent retests once per suite gives 19,226
checks, excluding the separate training examples and numerical audits.

## Batch W — PPO updates and sampled control (2026-12-12)

216. **Bounded PPO training.** [ppo_update!](rl/ppo_update.jl) filters
     invalid observations, shuffles a fixed rollout each epoch and retains
     the final partial minibatch. A single norm bound applies across the
     network. The full-rollout KL can stop further epochs. Tests check
     actual parameter deltas against a reference gradient and verify that
     an already stale rollout cannot consume a shuffle or an optimizer step.
217. **Sampled control.** The [PPO example](examples/gridworld_ppo.jl)
     trains using environment transitions. It evaluates the greedy policy
     at every nonterminal state and computes the stochastic policy's value
     by solving a finite Markov model. All three initializations yielded
     shortest greedy routes from each start. The stochastic policies had
     99.95–99.96% goal probability by 16 steps on this training grid.
218. **Runner headroom.** Two complete E2E runs took 907 and 962 seconds,
     exceeding the old local default. This suite now gets 1,800 seconds.
     Other defaults remain 900 seconds. Explicit limits still apply to all
     selected commands. Reports include the resolved limits.

**Local checks.** All 700 RL tests passed. Python 3.10 and 3.12 each passed
32 runner checks. The 30-suite combined report has 19,272 counted checks.

## Batch X — learned offsets and shifted sequence generation (2026-12-12)

219. **Relative attention.** Each encoder, decoder and cross-attention
     block can learn its own per-head bias for clipped key-minus-query
     offsets. A zero radius preserves the previous model. Tests check
     repeated-bucket gradients, zero initialization, Adam updates, cached
     chunk offsets, greedy decoding and independent beam prefixes.
220. **Controlled comparison.** The [shifted substitution experiment](examples/RELATIVE_SHIFT_STUDY.md)
     trained five configurations with three initializations each before
     evaluating the held-out sequences. On lengths 9, 10 and 12 the exact
     generation rates were 0% without positions, 13.86% with additive
     sinusoids, 100% with rotation, 99.67% with learned bias, and 100% with
     both. All 45,600 cached test outputs matched full-prefix decoding.
     This fixed one-token shift leaves the two rotary variants tied.
221. **Reproduction.** A fresh checkout plus the Batch W patch reproduced
     the same Git tree after offline instantiation and a full run of all
     30 suites. It passed 19,272 counted checks, including the 1,900 E2E
     checks in 1,002 seconds. Retesting the four affected suites after
     Batch X brings the merged count to 19,333.

## Batch Y — continuous traffic clearance (2026-12-12)

222. **Two-sided constraints.** [GapConstraint](astar/clearance.jl)
     combines a fixed distance with a time headway on the positive part
     of the follower's velocity. The solver checks the start and every
     candidate edge. The path audit reports the limiting edge, time,
     signed margin and feasibility for each requested actor.
223. **Continuous minima.** Two quadratic minima suffice even when the
     follower reverses. The audit includes stored and integrated states.
     Exact binary rational comparisons recover the earlier minimum in
     ties and the correct time when large offsets hide small differences.
224. **Independent validation.** On Julia 1.10 and 1.12 the
     [interpolation oracle](benchmarks/astar_clearance.jl) checked
     20,000 edges per version. Each also compared 60,000 short searches
     with exhaustive enumeration, half with front and rear constraints.
     All uniform-cost results agreed. All five default search benchmarks
     retained identical paths, costs and counters.

**Local checks.** The A* suite passed 811 checks, including 100 new ones.
The merged 30-suite report contains 19,436 counted checks.

## Batch Z — additive attention masking (2026-12-12)

225. **Hard blocks.** A column of `-Inf` biases previously produced NaN
     weights and gradients. Blocked columns now have finite softmax inputs
     and zero contributions. The tests cover seven mask shapes, broadcasting
     gradients and learned relative bias in the attention layer.
226. **Extreme finite scores.** Accumulation promotes half precision.
     Large logits use scaled sums with an explicit rounding residual.
     A [2,304-bit check](benchmarks/attention_mask.jl) compared weights
     and derivatives for 6,144 columns across Float16, Float32 and Float64.
     All three maximum errors were below eight machine epsilons per type.

**Local checks.** The 1,448 DL checks and the copy-training example passed.
The merged 30-suite report contains 19,517 counted checks.

## Batch AA — adaptive field integration (2026-12-12)

227. **Reusable field outputs.** Heun and RK4 previously overwrote earlier
     slopes when a callable returned its scratch array repeatedly. For
     velocity equal to time, a single step gave 1 instead of 0.5. Fixed
     samplers now preserve the slopes they need, handle overflow when
     averaging large finite slopes and accumulate Float16 inputs in Float32.
228. **Adaptive CPU sampler.** [Dormand–Prince 5(4)](diffusion/adaptive.jl)
     controls error per element, reuses endpoint derivatives, retries
     rejected steps and supports both integration directions. The quartic
     continuous extension returns requested samples without extra field
     calls. Tests verify the order conditions using exact fractions.
229. **Analytic checks.** On each of Julia 1.10 and 1.12, the
     [flow audit](benchmarks/adaptive_flow.jl) verified 10,000 batches of
     oscillators. Maximum normalized errors across endpoints, intermediate
     samples and round trips were below 4.4e-8. A smaller audit runs in
     the offline matrix and the diffusion CI job.

**Local checks.** The module passed 668 checks, including 293 new ones.
Both Python versions passed the 32 runner checks. The merged report has
31 suites and 19,813 counted checks.

## Batch AB — reproducible and checked flow updates (2026-12-12)

230. **Controlled sampling.** Training and evaluation accept a caller's
     unscaled noise and time matrices. Uniform and logit-normal schedules
     can share source noise independently of time draws. The same explicit
     inputs reproduce the pre-update loss without consuming random numbers.
231. **Complete gradients and candidate validation.** The new
     [update path](diffusion/training_update.jl) can bound a single
     whole-network gradient norm. It checks parameters, optimizer moments
     and EMA candidates in destination precision before writing. Tests
     include a failure at the last bias and overflow in a narrower EMA.
232. **Compatibility.** On Julia 1.10 and 1.12, eight seeded runs of
     100 steps each matched the earlier implementation's ordinary updates
     exactly. The candidate buffers added about 9–56 KB per step on the
     small 1.12 test model.

**Local checks.** The 180 additional checks passed on both Julia versions.
The 1.12 diffusion suite passed all 848 checks. The merged 31-suite report
now has 19,995 counted checks.

## Batch AC — conditional flow generation (2026-12-12)

233. **Paired study.** The [conditional mixture experiment](examples/CONDITIONAL_FLOW_STUDY.md)
     trained two time distributions with identical initial models and
     shared conditions, data and source noise in each of three pairs.
     Uniform sampling had lower mean absolute quantile error on all
     three pairs, averaging 0.037307 versus 0.056571. Logit-normal time
     sampling came closer to the small target mass between the two modes.
234. **Independent reference.** The analytic conditional velocity transported
     the normal quantiles to the mixture quantiles with maximum absolute
     error below 1.02e-11. For the learned fields the adaptive solution
     and 256-step RK4 differed by less than 3.4e-9 on average in each
     group. A low distribution error with a coarse solver can conceal
     large pointwise changes in the generated outputs.

**Local checks.** The six training runs and 30 evaluations completed on
CPU. The core and inventory retests passed. The merged 31-suite report
has 19,996 counted checks, separate from this longer study.

## Batch AD — aligned flow batches across modules (2026-12-13)

235. **Time axes.** The experiment module previously broadcast a length-B
     vector over features, turning a 1 × 3 target into a 3 × 3 state. All
     three [flow interfaces](docs/FLOW_SAMPLING.md) now align the times
     with the final axis. Explicit noise and times reproduce both trajectory
     and world model losses.
236. **Stage semantics.** Diffusion and experiments share the fixed-step
     implementation. The E2E solver preserves its Float32 time-vector API
     and source archive boundaries. Each solver checks the complete state
     shape and retains intermediate slopes when a field reuses its output.
237. **Cross-check.** The new [consistency audit](benchmarks/flow_consistency.jl)
     checked 20,000 batches of ranks one to five, three input derivatives
     and the state Jacobians for all four fixed methods. A new run of all
     six Batch AC trainings and 30 evaluations reproduced the entire
     earlier log byte for byte.

**Local checks.** The E2E suite passed 2,025 checks in 26 minutes 20 seconds.
The experiment suite passed 336 and diffusion passed 889. The merged report
has 32 suites and 20,270 counted checks. The prior Batch AA patch separately
reproduced all 31 of its suites and 19,813 checks in a clean checkout.

## Batch AE — reproducible offline reports (2026-12-13)

238. **Input inventory.** The serial and parallel runners record relative
     paths and SHA-256 values for sources, environment files and selected
     fixtures. Finishing each run includes another inventory to detect
     input changes. Log hashes are recorded as suites exit, including for
     examples that have no assertion totals.
239. **Report verification.** [The report reader](docs/OFFLINE_REGRESSION.md)
     can require matching input sets, compare them with the current checkout,
     and check coverage against the current suite list. Replaced logs are
     excluded from counts. Legacy reports remain readable with an explicit
     unrecorded status. Fully superseded reports no longer affect verification.

**Local checks.** Python 3.10 and 3.12 passed 41 tests each. Two independent
locations produced matching input inventories. Six retained logs verified
against the checkout, with 1,013 counted checks in that selection.

## Batch AF — Julia 1.12 learning environments (2026-12-13)

240. **Reproducible resolution.** Two independent checkouts differed in
     five dependency manifests. Versioned manifests now preserve the
     original training resolution for DL, RL and experiments, plus the
     clean initialization of embedding and diffusion. Existing project
     files and fallback manifests remain unchanged.
241. **Comparison.** A second offline installation in a checkout containing
     only repository files matched all 480 recorded inputs. The collector
     lists byte-identical fallback manifests separately. A fallback with
     different contents still affects the input identifier.
242. **Replays.** The DQN and PPO grid examples and the full 15-model
     shifted sequence study reproduced byte-identical logs across the two
     [dependency sets](docs/OFFLINE_REGRESSION.md). The seven versioned
     manifests passed 35 structural checks on both Julia versions.

**Local checks.** Julia 1.10.12 and 1.12.6 each passed 756 core checks.
Python 3.10 and 3.12 each passed 42 runner checks. The verified selection
across the two locations passed all five suites and 989 counted checks.

## Batch AG — reachability bounds for optimal search (2026-12-13)

243. **Optional guidance.** With `optimal=true`, positive `lookahead`
     propagates optimistic position and velocity intervals. Distances
     between successive intervals lower-bound travel cost. Dead branches
     can be excluded before queue insertion. A cheaper route can reopen
     a previously expanded state.
244. **Discrete reference.** On Julia 1.12, 60,000 cases including 30,000
     with traffic matched exhaustive search. Expansions fell from 3,516,261
     to 453,827. The [decimal-step audit](benchmarks/astar_lookahead.jl)
     checked 50,000 more scenarios and over ten million states. Julia 1.10
     passed both stress tests independently.
245. **Timing.** The [four reachable scenarios](benchmarks/astar_guidance.jl)
     ran 7.72–24.19 times faster in a local single-thread Julia 1.12 run.
     The weighted default retained bit-identical results on the earlier
     five search benchmarks. Timings depend on the horizon and constraints.

**Local checks.** All 877 A* tests passed. Six targeted suites with
1,679 counted checks passed input and log verification. The decimal-step
audit is included in the 33-suite matrix and the A* CI job.

## Batch AH — fixed speed with free final acceleration (2026-12-13)

246. **Boundary option.** For `PVA(p,v,NaN)`, the new
     [free-acceleration solver](traj/free_acceleration.jl) considers
     ramps, acceleration holds and speed-limited cruises. An explicit
     option keeps the default zero-acceleration convention available.
     An example from rest now reaches position 1/6 and speed 0.5 in one
     second, compared with 2.554436 seconds at zero final acceleration.
247. **Timing and synchronization.** Fixed-duration bounds at the requested
     speed support axis and waypoint selection. Reusing a recovery keeps
     the original braking commands, constructs the rest from the recovered
     state and reintegrates from the original start. Lower-precision inputs
     on the new path promote to Float64.
248. **Validation.** Each of Julia 1.10 and 1.12 passed one million
     [feasible targets and timed reconstructions](benchmarks/free_acceleration.jl),
     100,000 cases with independent lower bounds on time, and 10,000
     recoveries. Exact rational checks identified rounded inputs where the
     specified horizon would necessarily violate a speed bound.
249. **Regression evidence.** A fresh checkout of the earlier Batch AE
     tree passed all 32 suites and 20,279 counted checks with matching
     input inventories and log hashes. Full E2E took 33 minutes 13 seconds.

**Local checks.** All 211 new cases passed on Julia 1.10 and 1.12. The
1.12 trajectory suite passed 7,666 checks. Eleven affected suites passed
9,388 checks with verified logs. The new audit is in the 34-suite matrix.

## Batch AI — E2E regression runtime (2026-12-13)

250. **Scoped module reuse.** Aggregate tests can share one compiled model
     module. The visual renderer fixture has its own module and the original
     context is restored after each group. Direct invocations remain
     independent. The driver reports start, duration, allocation and
     compilation information for every file.
251. **Timing and controls.** The new driver passed the same 2,041 checks
     in isolated, shared and low-optimization runs. The two default compiler
     runs had identical non-timing output. One metric differed by one Float32
     step with `-O0`, so [fast E2E](docs/OFFLINE_REGRESSION.md) is opt-in.
     Local E2E now gets 40 minutes, and its CI job gets 45 minutes.

**Local checks.** Both Python versions passed 44 runner tests. The final
six-suite fast selection passed 3,101 checks with verified inputs and logs.

## Batch AJ — continuous approach to a moving ball (2026-12-13)

252. **Distance and contact.** [Closest approach](traj/closest_approach.jl)
     handles asynchronous jerk switches and accelerating centers. It returns
     outward-rounded distance bounds, an estimated nearest time and a
     bracket for the first closed-ball contact. Exact root counts resolve
     tangency even away from all subdivision points.
253. **Independent checks.** On Julia 1.10 and 1.12, a
     [power-polynomial reference](benchmarks/closest_approach.jl) and
     rational projections verified 20,000 lines, 2,000 cubics and 400
     two-segment plans per version. Tests cover a sixth-order contact and
     a circle whose previous representable radius removes the contact.

**Local checks.** All 156 new assertions passed on both versions. Seven
affected suites passed 9,551 checks with matching input and log records.
The offline matrix now has 35 suites.

## Batch AK — offline motion lab (2026-12-13)

254. **Interactive example.** The [motion lab](examples/MOTION_LAB.md)
     exports one standalone HTML file with trajectory commands, discrete
     samples and continuous contact results. The time cursor links the
     motion diagram and distance graph. A CSV export uses the chosen
     radius and interval.
255. **Coverage.** The Julia test verifies the displayed trajectory formula,
     timing, contact decisions and export behavior. A separate local browser
     check exercised all 744 combinations and desktop and touch controls.
     It observed 69 misses in these four constructed examples, with no
     external requests. The source inventory includes the HTML template.

**Local checks.** Both Python versions passed 45 runner checks. Five
targeted suites passed 914 checks with verified inputs and logs. The
36-suite matrix includes both the continuous audit and the offline example.

## Batch AL — trajectories with fixed endpoints (2026-12-13)

256. **Time-weighted jerk coordinates.** A compact QR factorization separates
     three terminal conditions per axis from the free coefficients. The
     unmodified endpoints are checked after reconstruction.
257. **Continuous limits.** The bounded planner interpolates from a feasible
     reference using one fraction for all axes. It checks interior velocity
     extrema as well as knot values. On Julia 1.10 and 1.12, 113 checks,
     10,000 projection comparisons and 50,000 fraction comparisons passed.
     See the [trajectory guide](traj/OPTIMIZATION_REPORT.md).

## Batch AM — reproducible vehicle trajectories and offline checks

258. **Bicycle propagation.** [Single-step and multi-command motion](core/README.md)
     for rear, mass-centre and front references uses the circular arc in
     midpoint coordinates. The test suite compares 180 randomized cases with
     an independent high-precision construction about the rear turning centre.
259. **Integrated motion metrics.** [Windowed statistics](traj/motion_metrics.jl)
     integrate the squared speed, acceleration and jerk on each axis. Exact
     phase times follow the continuous contact audit. A separate three-point
     quadrature verified 100 randomized three-axis windows.
260. **Componentwise tolerances.** [Adaptive integration](diffusion/adaptive.jl)
     accepts different absolute and relative tolerances for features, samples
     or individual components of a batch. Scalar settings remain available.
     Explicit fused multiply-add in the local error estimate eliminated a
     rounding difference between equivalent scalar and matrix tolerances
     on Julia 1.10.11. All 927 standalone integration and motion metric
     checks passed there. The Julia 1.12.6 oscillator audit covered 10,000
     batches with a largest endpoint error below 7.23e-9.
261. **Offline drive lab.** [Three eight-second drives](examples/DRIVE_LAB.md)
     combine a longitudinal jerk plan, analytic rear-axle arcs and adaptive
     integration. Five Euler step sizes reveal the position error at 40 Hz.
     All 15 CSV downloads were checked against both displayed paths.
262. **Reproduction.** [The runner](docs/OFFLINE_REGRESSION.md) now includes
     the drive lab and the jerk-coordinate audit. The portable selection ran
     23 suites with an empty user depot on Julia 1.12.6 and verified 8,297
     assertions. The retry selector reuses only checked successes and builds
     commands from the current matrix. A* and trajectory projects now pin
     their separate Julia 1.12 plotting dependencies.

## Batch AN — steering sensitivity and faster repeated queries

263. **Steering sensitivity.** [Analytic Jacobians](core/README.md) cover the
     rear axle, centre of gravity and front axle. The [drive lab](examples/DRIVE_LAB.md)
     compares six persistent steering offsets against first-order predictions.
     A +1° offset on the 40 m alternating-turn drive displaced the endpoint
     by 4.93 m. The prediction missed it by 0.45 m. All 33 browser downloads
     passed independent trajectory checks. The 15 Euler files were byte-for-byte
     identical to the previous release.
264. **Windowed statistics.** [MotionMetricIndex](traj/motion_metrics.jl)
     stores exact phase boundaries and cumulative integrals. The 231-window
     benchmark matched direct integration, with median query time falling
     from 347.31 to 40.76 ms after 5.79 ms of construction on Julia 1.12.6.
     Exact clipping and zero-jerk padding also prevent false contacts after
     the end of a synchronized trajectory.
265. **Streaming samples.** [Adaptive integration](diffusion/adaptive.jl)
     can deliver each requested sample through a reusable callback buffer.
     A peak calculation over 10,001 samples of a 32 × 32 state allocated
     294,496 bytes versus 82,218,456 with full history on Julia 1.12.6.
266. **Search.** [Optimal A*](astar/OPTIMIZATION_REPORT.md) merges states
     that differ only in incoming jerk when no edge callback can observe it.
     The five-second target-cell benchmark expanded 11,448 nodes instead of
     24,015 at equal cost. Weighted search keeps its previous behaviour.
267. **Replay.** [IndexedReplayBuffer](rl/OPTIMIZATION_REPORT.md) updates
     priorities and samples individual entries in logarithmic time. At
     100,000 entries the median insertion, batch of 64 draws and priority
     update took 45.14 μs compared with 1,411.63 μs using the CDF.
     The existing CDF was faster at 1,000 entries and remains available.
268. **Regression shards.** [The runner](docs/OFFLINE_REGRESSION.md) divides a
     selection by matrix order or measured durations. The [manual workflow](.github/workflows/portable.yml)
     distributes portable checks across two jobs, then verifies complete shard
     coverage, source fingerprints and log digests on a fresh runner.
269. **Cross-checks.** The [offline report viewer](docs/regression_viewer.html)
     filters results, compares two summaries and saves a self-contained copy.
     Its checks covered partial runs, superseded sources, edited logs, missing
     counts and incomplete shards. [Drive lab CSV checks](examples/check_drive_lab.py)
     now verify the complete column order and all three predicted coordinates
     with a centred steering perturbation of one microradian.
270. **Dictionary keys.** [A* nodes](astar/astar_final.jl) use the same
     five-field tuple for dictionary equality and hashing. Signed zeros are
     distinct dictionary keys and NaNs at the same position compare equal
     under `isequal`. Numeric equality and the search's state keys are unchanged.

## Batch AO — adjacent windows, replay storage and narrow pulses

271. **Motion statistics.** [Adjacent windows](traj/OPTIMIZATION_REPORT.md)
     reuse the exact prefix at each shared boundary. On the DSW Julia 1.12.6
     CPU benchmark, 1,000 windows on three axes took a median 50.80 ms in
     one batch and 175.50 ms with separate indexed queries. Both matched
     direct integration.
272. **Replay.** [Indexed sampling](rl/OPTIMIZATION_REPORT.md) accepts
     reusable output vectors with `sample_batch!`. A warmed draw of 64
     integers allocated 0 bytes in the reuse path and 1,472 bytes in the
     allocating path at all three tested capacities. These measurements
     cover sampling alone.
273. **Adaptive flow.** [Prescribed step boundaries](diffusion/OPTIMIZATION_REPORT.md)
     resolve a continuous triangular pulse missed by dense sampling alone.
     The three known breakpoints required 49 field evaluations, compared
     with 24,577 under a global step cap. Both reached a maximum absolute
     sample error below 6e-14.

## Batch AP — motion and policy replay

274. **Windowed motion.** The [motion lab](examples/MOTION_LAB.md) links
     playback, the highlighted window, exact RMS values and two CSV exports.
     An offline browser check used independent three-point quadrature to
     verify all 750 windows and checked 774 point samples across 48 files.
275. **Continuous replay.** The [adaptive flow check](benchmarks/motion_replay.jl)
     reconstructs the motion lab scenes from the acceleration schedule in
     both directions. Supplying 14 known switches on the three-segment path
     reduced forward field calls from 3,349 to 919 while improving the
     maximum position error from 1.55e-7 m to 1.30e-14 m.
276. **Double DQN.** The [replay experiment](examples/GRIDWORLD_REPLAY.md)
     compares matching updates from allocating and preallocated samplers.
     All six settings matched within each run. Two x86-64 hosts produced
     identical CSV files with a generic Julia target and a common Haswell
     OpenBLAS kernel. Native settings produced different greedy paths.
277. **Regression scope.** The [offline matrix](docs/OFFLINE_REGRESSION.md)
     includes both new replay checks. The syntax and Pluto scans skip
     generated directories, including frozen snapshots under motion/runs.
     On DSW, 24 portable suites and the replay training suite passed with
     10,713 counted assertions and 25 verified logs.

## Batch AQ — GridWorld policy stability

278. **Paired learning rates.** [Double DQN](examples/GRIDWORLD_STABILITY.md)
     with constant Adam learning rate 0.005 revisited a wall after learning
     shortest paths for every start. On 12 new seeds, lowering the rate to
     0.0005 after update 600 yielded shortest paths from all 14 starts at
     updates 1,200, 1,800 and 2,400 in both replay settings. With the
     constant rate, 7 uniform and 2 prioritized runs met the same criterion
     on the native DSW configuration.
279. **Independent replay.** A [standard-library checker](examples/check_gridworld_stability.py)
     recomputes shortest paths, Q errors and greedy outcomes at 600
     checkpoints. It checks common prefixes and the original 12 reference
     digests across two CPU configurations. The portable matrix includes
     both the archived outputs and corruption tests.
280. **Policy viewer.** An [offline comparison](examples/export_gridworld_stability.py)
     links the starting cell and checkpoint across both schedules. Chromium
     checks exercised 150 settings per configuration, including routes,
     action counts, Q values and distributions for the original and new seeds.

## Batch AR — policy stability across grid sizes

281. **Map scale.** [Six layouts](examples/GRIDWORLD_SCALE.md) compare
     equal updates with equal average draws per transition. The study uses
     12 new seeds and a separate historical control. Each map is trained
     from scratch. On the 8 × 9 layout with the trap above the goal, lowering
     the learning rate after 600 updates increased the number of perfect
     prioritized policies at update 1,200 from 2 to 8, while the uniform
     replay count fell from 6 to 3.
282. **Validation.** Independent BFS and rollout checks covered 2,948
     checkpoints and 136,024 detailed policy cells. The portable suite
     verifies the compact action archive. Full checks additionally verify
     per-action Q values and draw counts during the shard merge.
283. **Failure analysis.** A separate [dense replay](evidence/gridworld-scale/exit-9622.png)
     of seed 9622 found 51 consecutive measurements with zero arrivals.
     Changing only the action just before the goal restored 936 of 3,570
     failed routes. This diagnostic edit is excluded from the study scores.

## Batch AS — replay coverage and checkpoint selection

284. **Replay intervention.** [The historical run](examples/GRIDWORLD_REFRESH.md)
     matched all 226 baseline checkpoints. Replacing one batch in ten with
     cyclic samples shortened the observed outage on seed 9622. Across
     24 fresh seeds, 3,891 of 4,536 post-intervention checks had shortest
     paths from every start, compared with 3,896 for ordinary prioritized replay.
285. **Checkpoint selection.** On another 24 seeds, selecting the smallest
     Bellman residual observed so far improved the perfect-checkpoint count
     on 15 seeds but reduced the total. A third cohort tested a strict
     value-ascent condition. The extra condition improved ten checkpoints
     on one seed over residual selection alone.
286. **Reproduction.** Two portable suites validate the compact archives
     and recompute policy outcomes. Raw runs additionally retain every
     replay draw and all checkpoint Q values. A browser check compared
     the [offline viewer](examples/export_gridworld_refresh.py) with its
     underlying CSV across 25 seeds and four viewport widths.

## Batch AT — checkpoint selection across layouts

287. **Paired selection.** [Six layouts](examples/GRIDWORLD_TRANSFER.md)
     compare five selectors at 3,744 evaluation points. With a constant
     learning rate, filtering the greedy transition graph before minimizing
     the Bellman residual increased the number of perfect evaluations from
     1,295 to 1,835 out of 1,872 versus the latest checkpoint. With a rate
     drop, the corresponding counts were 1,849 and 1,856.
288. **Streaming picker.** The [Julia picker](examples/gridworld_picker.jl)
     retains the latest and best eligible states. It matched the Python
     decisions across 5,510 checkpoints. Three fresh runs saved the chosen
     Flux parameters and reloaded them into distinct networks, including
     a detour and a fallback with no successful starts.
289. **Reproduction.** The [offline viewer](examples/export_gridworld_transfer.py)
     exposes both the timeline and the selected policy. The portable matrix
     verifies archived Q values, greedy rollouts, prefix selection and the
     Julia API. DSW browser checks compared 360 pairs of policies.

## Batch AU — per-start detour limits

290. **Checkpoint selection.** The [streaming picker](examples/gridworld_picker.jl)
     accepts a maximum number of extra steps for every start. It reports the
     worst start and can replay a route up to its first repeated cell, trap or
     goal. The previous graph rule remains the default.
291. **Paired replay.** On the [same six maps](examples/GRIDWORLD_BUDGET.md),
     requiring shortest paths increased the number of perfect evaluations
     from 3,691 to 3,710 out of 3,744. All 19 improvements came from three
     training runs. Fallbacks rose from 28 to 34. The budgeted Flux demo
     restored two models and withheld the third when no candidate qualified.
292. **Reproduction.** Python and Julia independently checked decisions and
     route statistics for 5,510 checkpoints. A separate exhaustive test covers
     all 16,384 greedy policies on a 3 × 3 map. Chromium checks covered the
     [offline comparison](examples/export_gridworld_budget.py), including
     120 settings, 53 worked examples, route CSV downloads and four widths.

## Batch AV — eight reinforcement learning algorithms

293. **Continuous control.** [TD3 and SAC](examples/continuous_control.jl)
     share replay samples and use separate policy randomness. On a two-step
     regulator, mean discounted costs over three seeds were 0.07460 and
     0.07403. The analytic controller scored 0.07357.
294. **Offline learning.** [Discrete CQL and IQL](examples/gridworld_offline.jl)
     recovered shortest routes from all 14 starts in a fixed log with one
     missing action and optimistic initial Q values for that action.
295. **Return distributions.** [QR-DQN](examples/gridworld_quantile.jl)
     fits eight quantiles. [Rainbow](examples/gridworld_rainbow.jl) combines
     Double DQN, dueling noisy heads, C51, multi-step targets and prioritized
     replay. Its greedy policy improved from 3 to 14 shortest routes while
     the largest individual Q error increased.
296. **Tabular updates.** [Expected SARSA and Dyna-Q](examples/gridworld_planning.jl)
     compare policy expectations and planning on the same transition table.
     The [experiment guide](examples/RL_CONTROL.md) separates observed
     transitions from model updates and explains the evaluation limits.

## Batch AW — policy optimization, risk and exploration

297. **Continuous actions.** [Continuous PPO](examples/continuous_ppo.jl)
     stores the Gaussian sample before tanh to evaluate the updated policy
     at the original action. Three runs averaged 0.074091 on the two-step
     regulator with an analytic optimum of 0.073568.
298. **Return distributions.** [Double IQN](examples/iqn.jl) estimates the
     value of waiting for a random payoff. The trained policy preferred
     waiting on average and taking the fixed reward for the lower fifth
     of the return distribution.
299. **Offline control.** [Discrete BCQ and behavior cloning](examples/gridworld_bcq.jl)
     share the same 56 observations. Holding BCQ weights fixed, thresholds
     of 0, 0.3 and 1 produced 0, 14 and 3 shortest routes out of 14.
300. **Delayed rewards.** [SARSA(λ) and Watkins Q(λ)](examples/delayed_credit.jl)
     agree on a greedy path. An exploratory action cuts the earlier
     Watkins traces and changes which states receive the final reward.
301. **Exploration.** [UCB1, Thompson sampling and EXP3](examples/bandit_exploration.jl)
     use paired potential rewards over 100 trials. [Random Network
     Distillation](examples/rnd_novelty.jl) checks novelty against the
     analytic decay of a linear predictor. The [experiment guide](examples/RL_EXPLORATION.md)
     includes all six commands and their evaluation criteria.

## Batch AX — cooperative control, imitation and planning

302. **Cooperative decisions.** [VDN and QMIX](examples/cooperative_control.jl)
     chose the optimal joint action in all eight states. The shared agent
     network receives no agent ID. The [experiment guide](examples/RL_TEAMS.md)
     derives the resulting lower bound of 0.125 on VDN's mean absolute Q error.
303. **Imitation.** [SQIL with Soft Q-Learning and GAIL](examples/imitation.jl)
     learned a two-action sequence with zero environment reward. Its exact
     probability rose from 0.25 to 0.9932 and 0.9909, respectively.
304. **Discrete actor-critic.** [SAC and AWAC](examples/discrete_actor_critic.jl)
     trained on the same eight transitions. The learned action probabilities
     matched their respective analytical solutions within 3 × 10⁻⁷.
305. **Offline continuous control.** [TD3+BC](examples/td3_bc.jl) uses a
     critic that fits logged actions exactly but overestimates unseen ones.
     Adding a cloning penalty raised mean reward from 0.7690 to 0.9874.
306. **Intrinsic reward.** [ICM](examples/curiosity.jl) identified all six
     observed actions. Reversing the dynamics after training increased the
     mean prediction bonus from 0.00018 to 11.377.
307. **Planning.** [Prioritized sweeping and Double Q-Learning](examples/gridworld_sweeping.jl)
     recovered the shortest path from all 14 starts using 56 model updates
     and 2,240 direct updates, respectively. The [recorded outputs](evidence/rl-teams/results.txt)
     include the one-pass Q-Learning baseline.

## Batch AY — return estimation and cooperative policies

308. **Learned quantile boundaries.** [FQF](examples/fqf.jl) recovered the
     analytical splits 0.6076252 and 0.3923748 on two reward curves. The
     controlled value head uses the known curve shapes. A second experiment
     using the standard IQN head learned all four Q values of a two-step
     decision problem within 0.00002 of their analytical targets.
309. **Team credit.** [MAPPO and COMA](examples/multiagent_policy.jl)
     achieved joint success probabilities of 0.99838 and 0.99517. COMA
     assigned zero advantage to a player unable to repair a teammate's
     mistake by changing only their own action.
310. **Offline continuous actions.** [IQL and AWAC](examples/continuous_offline.jl)
     fit a tanh Gaussian policy to eight records. Weighting the observed
     actions by advantage reversed the direction learned by behavior
     cloning. The [guide](examples/RL_RETURNS.md) derives the reference
     action and standard deviation.
311. **Off-policy trajectories.** [V-trace](examples/vtrace.jl) used 16
     fixed trajectories with known behavior probabilities. The learner's
     expected return rose from 0.525 to 0.99457 on the two-step task.
312. **Temporal abstraction.** [Semi-Markov and intra-option Q-learning](examples/options.jl)
     both identified the best stop on a five-stop route. Reusing transitions
     shared by multiple options reduced the primitive steps from 18 to 8.
313. **Episode returns.** [Monte Carlo control](examples/monte_carlo.jl)
     compares first and every visits on a self-loop. In a second example,
     weighting greedy suffixes by inverse behavior probability changed the
     value of continuing from 0.5 to 2/3, above the immediate payoff of 0.6.
     The [run log](evidence/rl-returns/results.txt) contains all six experiments.

## Batch AZ — planning, self-play and continuous control

314. **Finite MDPs.** [A two-stage investment](examples/finite_mdp.jl)
     changes its optimal action as the deadline approaches. Backward
     induction, value iteration, policy iteration and soft value iteration
     share the same transition tensor and legal action mask.
315. **Trajectory optimization.** [CEM and MPPI](examples/shooting.jl)
     drove a system from rest to a stop near the origin. Raising the MPPI
     sample count from 1,024 to 4,096 per iteration increased successful
     stops from eight to ten on the first ten seeds. All ten additional
     seeds met the same criteria.
316. **Adversarial planning.** [UCT and PUCT](examples/tree_search.jl)
     chose a guaranteed draw over a move that wins against seven of eight
     replies but loses against optimal play.
317. **Self-play.** [AlphaZero](examples/alphazero.jl) played 256 games
     of take-away. With search disabled, the policy chose the winning move
     at all six winning positions and the value head predicted all eight
     outcome signs correctly. The [guide](examples/RL_PLANNING.md)
     describes the game callbacks and training targets.
318. **Continuous offline learning.** [Continuous CQL](examples/continuous_cql.jl)
     and SAC fit both logged actions exactly. The conservative penalty
     raised the deterministic policy reward from 0.0665 to 0.9996 on this
     quadratic example.
319. **Cooperative control.** [MADDPG](examples/maddpg.jl) trained two
     local actors using centralized critics. The maximum absolute error
     over 32 held-out action values was below 0.000005.
320. **Learned termination.** [Option-Critic](examples/option_critic.jl)
     learned to switch skills midway through a four-stage task. Expected
     correct decisions rose from 2 with forced continuation to 3.996547.
     The [run log](evidence/rl-planning/results.txt) includes all seven
     experiments and the planning budget sweep.

## Batch BA — policy evaluation and learning from logged decisions

321. **Off-policy evaluation.** [Six estimators](examples/off_policy_evaluation.jl)
     score every possible log of three episodes in a two-stage task.
     With a misspecified value model, DR still recovered the correct mean
     of 3.275. The [guide](examples/RL_BATCH.md) explains how early
     termination changes the normalization of per-decision weights.
322. **Batch control.** [FQE, FQI, SPIBB and KL regularization](examples/batch_control.jl)
     use a log with one lucky jackpot. FQI chose the rare action with
     probability one. Keeping its baseline probability at 5% with SPIBB
     raised the true expected return from −0.9 to 1.665 in this task.
323. **Continuous offline actions.** [BCQ](examples/continuous_bcq.jl)
     trained a conditional VAE, a bounded perturbation policy and twin
     critics. Selecting among 16 candidates and perturbing them raised
     the mean reward from 0.257 for the first unmodified draw to 0.565.
324. **Continuous imitation.** [SQIL and GAIL](examples/continuous_imitation.jl)
     learned to reproduce a continuous expert action. SQIL used balanced
     replay with SAC. GAIL used fresh policy samples and a discriminator
     to supply rewards to a PPO learner.
325. **Model-based policy optimization.** [MBPO](examples/mbpo.jl)
     trained three Gaussian dynamics networks and combined short simulated
     rollouts with real transitions for 200 SAC updates. On the true
     dynamics, mean discounted cost fell from 0.23684 to 0.02439.
     The [run log](evidence/rl-batch/results.txt) covers all five examples.

## Batch BB — sequence learning and task adaptation

326. **Contextual bandits.** [LinUCB and linear Thompson sampling](examples/contextual_bandits.jl)
     use the features of five new candidates each round. Over 800 rounds
     their mean cumulative pseudo-regret was 3.16 and 9.45 respectively.
     UCB1, which tracks only slot numbers, averaged 248.82 over the same
     ten seeds. See the [guide](examples/RL_ADAPTATION.md) for the setup.
327. **Exact policy search.** [Tabular policy gradients, natural gradients and TRPO](examples/policy_search.jl)
     optimize a delayed choice in a known finite MDP. TRPO reached the
     analytic return of 1.532258 to six decimal places. Its largest mean
     old-to-new KL was 0.02956 under a limit of 0.03.
328. **Meta-learning.** [MAML, FOMAML and Reptile](examples/meta_policy.jl)
     learn an initialization for two kinds of reward model. After one
     inner gradient update, MAML matched the best return found by an
     independent grid search. Its outer gradient differentiates through
     every adaptation step using Hessian-vector products.
329. **Memory across episodes.** [RL²](examples/rl2.jl) learned to exploit
     the outcome of an earlier pull. Clearing memory and feedback at the
     episode boundary reduced success on the second pull from 99.998% to
     50% across the enumerated training paths.
330. **Recurrent replay.** [Recurrent Double DQN](examples/recurrent_dqn.jl)
     trained a GRU with prioritized fragments, separate burn-in for the
     two networks and multi-step targets. The single-process learner
     recalled both cues. Its largest report-time Q error was 0.000650.
331. **Return conditioning.** A discrete [Decision Transformer](examples/decision_transformer.jl)
     followed two recorded paths from identical observations. Changing
     the requested return from 0 to 2 reversed its first action. The
     [run log](evidence/rl-adaptation/results.txt) includes all six CPU examples.

## Batch BC — multi-clip SuperMimic training and evaluation

332. **Balanced resets.** [Four CPU trackers](motion/notes/multiclip.md)
     can draw a reference clip uniformly, then focus on difficult frames
     within that clip. Short final bins keep their actual duration.
333. **Checkpoint selection.** [Full-clip evaluation](motion/src/mimic/selection.jl)
     ranks snapshots by successful completions and normalized returns.
     On a synthetic bilateral arm motion in MuJoCo, XMimic selected
     iteration two and ∇Mimic retained its initialization. The final
     policy is still saved separately.
334. **Residual policy distillation.** A [5,489-parameter student](motion/scripts/mimic_distill.jl)
     imitated two 8,797-parameter teachers. It completed all 75 steps of
     the bilateral clip but still failed on step 80 of the 105-step
     right-arm clip. See the [independent replay](motion/benchmark_results/mimic/multiclip/student-replay.json).
335. **Continuous XSoma commands.** [Five consecutive commands](motion/src/xsoma/evaluation.jl)
     retain the gait clock and previous action. Native G1 measurements
     revealed that contact checks alone missed a fall. Collection,
     imagination and evaluation now also stop on low pelvis clearance
     or excessive tilt. The [three-iteration smoke run](motion/benchmark_results/mimic/multiclip/summary.json)
     ended at step 70 and marked the remaining commands as unreached.

## Batch BD — closed-loop SuperMimic refinement

336. **Adaptive resets.** [Training clip assessments](motion/src/mimic/curriculum.jl)
     move reset probability toward failures while retaining a uniform share
     for every motion. Four G1 trackers raised the probability of selecting
     the right-arm motion to 85.4%. Each actually reset only once during
     the three training iterations.
337. **Dataset aggregation.** [DAgger](motion/src/mimic/dagger.jl) lets a
     student control the simulator while frozen teachers label its states.
     The training set grew from 150 to 524 examples. Error on the first 125
     visited states fell 71.4%, but the student still fell on step 80 of
     the longer training clip.
338. **Cross-entropy policy search.** [A bounded bias update](motion/src/mimic/cem.jl)
     changed 29 decoder parameters in the offline student. All three search
     seeds completed the 105-step right-arm motion. Across the three slower
     synthetic motions they completed [four of nine trials](motion/benchmark_results/mimic/refinement/student.json).
339. **Velocity curriculum.** [XSoma](motion/src/xsoma/commands.jl) now
     supports progressive commands with synchronized switches in collection
     and imagined rollouts. In the [paired G1 runs](motion/notes/refinement.md),
     both training modes stopped at step 70 after three iterations and at
     step 71 after twenty iterations.

## Batch BE — native Julia NablaEngine for NablaMimic

340. **Floating-base dynamics.** The [Julia rigid-body solver](motion/src/nablaengine/dynamics.jl)
     computes joint-space inertia, velocity bias, gravity and point Jacobians.
     A [MuJoCo comparison](motion/scripts/check_nabla_physics.jl) covers
     32 G1 states, 960 body points and ten-step open-loop rollouts.
341. **Contact and differentiation.** [Ground impulses and joint stops](motion/src/nablaengine/contact.jl)
     use fixed projected Gauss–Seidel sweeps. A [discrete adjoint](motion/src/nablaengine/adjoint.jl)
     reverses the substeps and accumulates target gradients. All 72
     [directional checks](motion/benchmark_results/mimic/native/gradients.json)
     passed with unchanged contact branches.
342. **Native tracking.** [NablaMimic](motion/src/mimic/nabla.jl) now accepts
     Julia simulator streams. Use `--engine native` for collection, derivatives
     and evaluation. MuJoCo remains the default. Both paths validate the
     original NPZ joint matrix widths before reordering the columns.
343. **Reproduction and transfer.** A [two-link example](motion/scripts/nabla_demo.jl)
     reduced the endpoint error from 22.44 cm to 0.96 cm. In [G1 replay](motion/notes/nablaengine.md),
     both three-iteration policies completed two of three synthetic clips on
     each engine. Both stopped on step 80 of the 105-step right-arm motion.

## Batch BF — standing G1 balance and end-to-end Julia replay

344. **Motion archives.** The [Julia reader and writer](motion/src/nablaengine/motion.jl)
     support compressed motion NPZ files. The [reference generator](motion/scripts/nabla_references.jl)
     needs only the G1 XML. All 48,351 decoded Float32 state values matched
     the NumPy fixtures across six synthetic motions.
345. **Centroidal dynamics.** [NablaEngine](motion/src/nablaengine/centroidal.jl)
     reuses the floating-base mass matrix to compute the center of mass,
     its Jacobian and the centroidal momentum matrix. A [32-state check](motion/benchmark_results/mimic/balance/centroidal.json)
     compares the results with MuJoCo. [Step traces](motion/scripts/nabla_trace.jl)
     identify the height threshold as the reason the old right-arm replay
     ended at step 80.
346. **Standing control.** [Optional G1 feedback](motion/src/mimic/balance.jl)
     combines gravity compensation, reference feedforward and local balance
     feedback. With the same network, completion rose from two to six clips
     on each engine. In the [four-way comparison](motion/notes/balance.md)
     the controller alone scored slightly higher than the combined policy.
347. **Recovery.** [Initial velocity trials](motion/scripts/nabla_recovery.jl)
     measure recovery over six seconds. Both engines passed all four
     directions at 0.10 m/s with feedback. Neither passed at 0.50 m/s.
348. **Transfer and refinement.** Both 30-update policies lost two clips
     on each engine. The validation procedure selected the pre-update
     checkpoint. [Native CEM](motion/scripts/mimic_refine.jl) changed only
     output biases of the final Julia policy. Three search seeds completed
     17 of 18 replays on each engine in the [paired evaluation](motion/benchmark_results/mimic/balance/refinement.json).

## Batch BG — NablaMimic training stability at 30 updates

349. **Actor objective.** [NablaMimic](motion/src/mimic/nabla.jl) now uses
     discounted simulated rewards by default with G1 standing feedback.
     The critic still learns from TD(λ) targets. The original actor
     objective remains available via `--actor-objective bootstrap`.
350. **Variable-length windows.** The last valid target contributes one
     reward. Finished lanes skip the physics step and its pullback.
     [Tests](motion/test/nablaengine/windows.jl) cover mixed clip lengths,
     gradient clipping and regression on valid samples.
351. **Gradient checks.** A [three-step G1 test](motion/scripts/check_nabla_window.jl)
     compares the simulator adjoint with centered differences under both
     objectives. All 24 directional derivatives passed with unchanged
     contact branches.
352. **Deployment and validation.** [Paired replay](motion/scripts/nabla_drift.jl)
     compares neural residuals on identical reference states and tracks
     each checkpoint in closed loop. [Thirty-update tests](motion/notes/stability.md)
     check initial and final policies separately from model selection.

## Batch BH — NablaMimic online and averaged policies

353. **Deployment averaging.** The [training CLI](motion/scripts/mimic.jl)
     optionally maintains an exponential moving average of the actor
     weights. Save the online policy beside the deployment policy and
     replay both on the same validation schedule. Adaptive resets still
     use the online actor for NablaMimic.
354. **Offline reconstruction.** With one [snapshot per update](motion/notes/averaging.md),
     rebuild a deployment checkpoint for a different decay or stop at an
     earlier iteration. [The Julia tool](motion/scripts/nabla_average.jl)
     checks intermediate weights and normalization when the decay matches.
355. **Sustained references.** The [native generator](motion/scripts/nabla_references.jl)
     now creates four six-second motions, including overlapping reaches.
     [Tests](motion/test/nablaengine/references.jl) check joint order,
     timing, velocities and continuity.
356. **Sixty-update comparison.** [Paired evaluations](motion/notes/averaging.md)
     cover three seeds per simulator and distinguish training, validation
     and held-out clips. The [Python audit](motion/scripts/verify_mimic_runs.py)
     checks both validation schedules and the intermediate checkpoint files.

## Batch BI — NablaMimic multi-clip checkpoint selection

357. **Validation ranking.** [Training](motion/scripts/mimic.jl) supports
     ranking by the lowest clip return after comparing completion counts.
     Mean return remains the default. Compare decoded motions to reject
     duplicate validation clips and copies of training clips.
358. **Offline selection.** The [Julia selector](motion/scripts/nabla_select.jl)
     replays existing online and deployment checkpoints using the native
     engine. It copies the winning file and repeats the evaluation before
     publishing its report. [Python verification](motion/scripts/verify_nabla_selection.py)
     recomputes the ranking and checks the original and selected file hashes.
359. **Longer motions.** The [reference generator](motion/scripts/nabla_references.jl)
     adds relay, synchronized variable-duration reaches and offset cycles.
     These trials last eight to twelve seconds.
360. **Independent replay.** [Selection comparisons](motion/notes/selection.md)
     use six saved 60-update runs. Validation covers a short reach and a
     six-second sequence. Both engines evaluate the three new test clips.
     A separate comparison limits selection to the first 30 updates.

## Batch BJ — reusable Julia buffers and policy regression

361. **Replay sampling.** [Uniform and prioritized replay](rl/OPTIMIZATION_REPORT.md#复用回放采样数组)
     accept caller-owned outputs. Tests compare samples, slot indices, weights and
     random streams with the allocating reference across priorities and wraparound.
362. **Repeated planning.** A [search workspace](astar/workspace.jl) reuses the
     open set, node pool and state indices across A* calls. Returned paths remain
     independent when the workspace is reset or a predicate interrupts a search.
363. **Walker inference.** The [buffered controller](tdmpc2/src/scratch_controller.jl)
     shares read-only weights between episodes and keeps per-environment state.
     The [benchmark](tdmpc2/scripts/benchmark_walk.jl) compares both gait policies
     against the original actions before timing the same observations.
364. **Policy evidence.** The [offline audit](examples/policy_audit.py) checks
     archived Playground, PushT, BimanualACT and TD-MPC2 results. The
     [policies profile](docs/OFFLINE_REGRESSION.md#机器人策略回归) adds four
     independent Julia suites to the Python checks. Reports track the inputs
     that produced these results, including archived trajectories and policies.

## Batch BK — delayed rewards and policy learning

365. [True Online TD(λ) and SARSA(λ)](rl/TRUE_ONLINE.md) carry a Dutch trace
     across observations. Tests compare every prefix of a trajectory with an
     independently recomputed online forward view.
366. [Expectile TD, SARSA and Q-learning](rl/EXPECTILE_CONTROL.md) put different
     weights on positive and negative prediction errors. Tests check the fixed
     point on a two-outcome distribution and its propagation to earlier states.
367. [R-MAX and MBIE-EB](rl/OPTIMISTIC_MODEL.md) share transition counts.
     R-MAX freezes a state-action estimate at its visit threshold. MBIE-EB
     keeps updating it and reduces the exploration bonus as visits accumulate.
368. [LSTDQ and LSPI](rl/LEAST_SQUARES.md) evaluate and improve policies from
     a fixed batch. The [five-step experiment](examples/RL_DELAYED_CHOICE.md)
     compares LSPI with three expectile policies on the same R-MAX records.

## Batch BL — recurrent replay with multiple actors

369. [Recurrent actors](rl/recurrent_actor.jl) capture the hidden state before
     each replay window. Overlapping windows stay within one episode and
     keep the last observation for bootstrapping at time limits.
370. [Distributed collection](rl/recurrent_workers.jl) sends the current
     network to Julia workers each round. The learner waits for all workers
     before inserting sequences in a reproducible order.
371. [Value rescaling](rl/recurrent_dqn.jl) converts bootstrap values back to
     return units before adding rewards. The [R2D2 experiment](examples/RL_R2D2.md)
     checks the learned values against analytic returns with two local actors.

## Batch BM — overlapping recurrent collection and learning

372. [Round handles](rl/recurrent_workers.jl) let the learner train while
     workers collect with the dispatched policy. A round can be committed
     once or discarded. Worker failures leave replay unchanged.
373. The [cue experiment](examples/RL_R2D2.md) records the policy version
     and update lag for each incoming batch. [Worker tests](rl/test_recurrent_workers.jl)
     hold one actor before its first action while the learner changes weights,
     then compare both actors' sequences with synchronous collection.

## Batch BN — independent recurrent actors and recorded delivery order

374. [Independent collection](rl/recurrent_stream.jl) accepts a batch from one
     actor and dispatches its next request without waiting for the others.
     A lag limit can exclude outdated sequences from replay.
375. [Delivery tests](rl/test_recurrent_stream.jl) hold back one actor and
     check the faster actor can deliver twice. The [training example](examples/RL_R2D2_STREAM.md)
     uses recorded actor indices to reproduce the order of learner updates.

## Batch BO — replacing an interrupted recurrent actor

376. [Recurrent streams](rl/recurrent_stream.jl) can reserve workers to
     repeat an interrupted batch with the original seed and policy snapshot.
     [Worker tests](rl/test_recurrent_failover.jl) distinguish process exits
     from errors raised by the environment.
377. The [three-worker experiment](examples/r2d2_failover.jl) removes an
     actor after one episode and changes the learner's greedy action. All
     [24 replay sequences](evidence/rl-r2d2/failover.txt) match the control.

## Batch BP — resuming a recurrent learner on new processes

378. [Stream snapshots](rl/recurrent_resume.jl) retain completed but
     undelivered batches and the remaining actor order. [Tests](rl/test_recurrent_resume.jl)
     restore the same snapshot twice, reassign workers and check that
     replay changes in one run cannot affect the other.
379. The [cue training example](examples/r2d2_resume.jl) stops after 70
     updates and restores the networks, optimizer and prioritized replay
     for the remaining 130. [Checkpoint tests](examples/test_r2d2_resume.jl)
     check pending batches, subsequent sampling and damaged files.

## Batch BQ — restarting the local R2D2 learner

380. The [learner](examples/r2d2_supervised.jl) periodically saves a checkpoint
     after flushing its batch log. The [supervisor](scripts/r2d2_supervisor.py)
     restarts from the latest published batch and keeps each attempt's output.
381. [Restart tests](scripts/tests/test_r2d2_supervisor.py) cover repeated exits,
     interrupted logs, retry limits and cleanup of detached workers on Linux.
     The [cue experiment](examples/RL_R2D2_STREAM.md#学习进程异常退出后自动重启)
     distinguishes repeated computations from updates retained in the model.

## Batch BR — detecting stalled R2D2 training

382. The [learner](examples/r2d2_supervised.jl) reports a batch after all ten
     updates and target synchronization. The [supervisor](scripts/r2d2_supervisor.py)
     can allow extra time for Julia to compile and finish the first batch of
     each attempt.
383. [Watchdog tests](scripts/tests/test_r2d2_watchdog.py) cover interrupted
     progress writes, startup timeouts and the shared restart limit. The
     [Linux experiment](examples/RL_R2D2_STREAM.md#检测训练停滞) compares a
     scheduled pause and an external SIGSTOP with uninterrupted training.

## Batch BS — replacing an unresponsive R2D2 actor

384. [Collection streams](rl/recurrent_stream.jl) can time out individual
     requests. A spare retries the batch with the original policy and seed.
     The learner records the affected actor, worker and batch and ignores
     late results. [Resumed streams](rl/recurrent_resume.jl) can use a new
     timeout for future requests.
385. [Tests](rl/test_recurrent_timeout.jl) cover timeouts while taking a
     snapshot, missing spares and closing a stream with work in flight.
     The [failover example](examples/r2d2_failover.jl) lets the original
     worker finish after a spare takes over and compares all 24 sequences
     with [uninterrupted collection](evidence/rl-r2d2/failover.txt).

## Batch BT — reopening interrupted R2D2 runs

386. The [supervisor](scripts/r2d2_supervisor.py) can reopen an unfinished
     private run with `--resume`. The [attempt history](scripts/r2d2_run.py)
     preserves checkpoint intervals and log boundaries across invocations.
     [Recovery tests](scripts/tests/test_r2d2_supervisor_resume.py) cover
     multiple interruptions, partial writes and inconsistent records.
387. A [Linux guard](scripts/r2d2_guard.py) holds the directory lock while
     cleaning up the learner and detached workers after supervisor loss.
     The [process test](scripts/tests/test_r2d2_guard.py) verifies that a
     competing invocation cannot start during cleanup. The [Julia runs](evidence/rl-r2d2/supervisor-resume.txt)
     compare the restored logs with uninterrupted training.

## Batch BU — transferring interrupted R2D2 runs

388. The [transfer tool](scripts/r2d2_transfer.py) exports completed
     checkpoints and the log rows they cover. [Archive checks](scripts/r2d2_archive.py)
     verify file names, size limits and digests before import. The
     [supervisor](scripts/r2d2_supervisor.py) rechecks the platform and
     learner sources before resuming a version 2 run.
389. [Transfer tests](scripts/tests/test_r2d2_transfer.py) exercise repeated
     interruptions and preserve attempt numbers. The [Julia experiment](evidence/rl-r2d2/transfer.txt)
     moves a run between separate checkouts on one Linux host and compares
     its final output with uninterrupted training.

## Batch BV — verifying an R2D2 transfer on a fresh runner

390. The [handoff commands](scripts/r2d2_handoff.py) produce a synthetic
     checkpoint and verify the downloaded bytes against a separate digest.
     The receiving process checks the committed prefix, resumed batches and
     analytical action values. [Tests](scripts/tests/test_r2d2_handoff.py)
     cover incorrect interruptions, altered results and rounding differences.
391. The [transfer workflow](.github/workflows/r2d2-transfer.yml) runs the
     two commands on separate GitHub-hosted runners. The first job uploads
     only the synthetic checkpoint archive and passes its digest as a job
     output. The second publishes the comparison in the run summary.
392. Reusing the same archive with [two OpenBLAS kernels](evidence/rl-r2d2/handoff.txt)
     preserved all batch records and changed the final action values.
     Verification checks the reported error at Julia's eight significant
     digits, including nonzero errors close to zero.
393. Both jobs at commit `b1867af` completed on GitHub-hosted runners.
     The [receiving job](evidence/rl-r2d2/handoff.txt) resumed at batch 11
     and matched all 24 lines of the reference log.

## Batch BW — Ape-X DQN with distributed actors

394. The [feedforward actor](rl/apex_actor.jl) builds one n-step transition
     per decision and estimates initial replay priorities from the dispatched
     online and target networks. [Actor tests](rl/test_apex_actor.jl) check
     the final, shorter windows for both terminal and time-limited episodes.
395. [Ape-X](rl/apex.jl) shares the bounded delivery queue with R2D2. A single
     learner owns replay and uses importance weights for the gradient, then
     refreshes priorities using unweighted residuals. [Worker tests](rl/test_apex_workers.jl)
     check network snapshots, stale batches and a hand-computed update.
396. The [three-step payout experiment](examples/RL_APEX.md) checks how
     discounting changes the preferred first action. All [ten runs](evidence/rl-apex/results.txt)
     chose the analytical optimum across five seeds and two discounts.
397. [Live collection and replay](evidence/rl-apex/live.txt) reproduced
     all 16 batch reports and all ten action values from a recorded
     delivery order with fresh networks and an empty replay buffer.

## Batch BX — an independent Ape-X replay worker

398. The [replay service](rl/apex_replay.jl) keeps the indexed priority tree,
     transitions and sampling RNG on a Julia worker. The learner forwards
     accepted actor batches and trains locally between replay operations.
399. [Replay tests](rl/test_apex_replay.jl) cover concurrent sampling and
     stale priority writes after partial and complete ring overwrites. Keys
     distinguish two replay pools even when they share a worker and slot.
400. The [three-worker comparison](examples/RL_APEX.md#让独立进程维护回放池)
     matched all 256 updates against a local ring. The [run log](evidence/rl-apex/replay.txt)
     records 768 insertions, 8,192 sampled positions and ten matching action
     values.

## Batch BY — restoring an Ape-X replay worker

401. [Replay checkpoints](rl/apex_restore.jl) preserve physical slots,
     priorities, sampling state and counters. The replacement worker rebuilds
     the priority tree in linear time and rejects the previous worker's keys.
402. [Restore tests](rl/test_apex_restore.jl) compare draws and weights after
     a ring wraps, check the next overwrite and reject damaged files and
     invalid priorities.
403. The [replacement experiment](examples/RL_APEX.md#从断点更换回放进程)
     removed the replay worker after update 128 while the learner and both
     actors stayed alive. All [128 subsequent updates](evidence/rl-apex/restore.txt)
     matched the uninterrupted run, including losses and TD errors.

## Batch BZ — checking replay across Julia sessions

404. The [restart experiment](examples/apex_restart.jl) runs two independent
     Julia sessions in sequence. After 14 insertions into five slots, the
     [second session](examples/test_apex_restart.jl) checks that the old keys
     are rejected and compares 32 batches with the uninterrupted reference.
405. A second checkpoint captures the ring while another task draws batches.
     The [test](examples/RL_APEX.md#跨会话核对抽样) uses the saved sample count to
     identify the expected next batch. The [run log](evidence/rl-apex/restart.txt)
     records the comparison.

## Batch CA — restarting the full Ape-X training session

406. [Actor snapshots](rl/apex.jl) retain the pending transitions, TD errors,
     policy versions and delivery schedule. Each restored stream owns its
     pending batches and can dispatch later requests to different workers.
407. [Training checkpoints](rl/apex_restore.jl) store the learner, actor queue
     and remote replay together. [Tests](rl/test_apex_resume.jl) compare the
     next momentum update and reject stale keys and damaged files.
408. The [payout experiment](examples/RL_APEX.md#恢复整个训练会话) stops after
     update 112 with two undelivered batches and a target last synchronized
     at update 96. The [verification run](evidence/rl-apex/training.txt)
     compares updates 113 through 256 against a fresh uninterrupted run.

## Batch CB — automatic restart after an Ape-X learner exits

409. The [learner](examples/apex_supervised.jl) writes a digest after each
     priority update and saves the complete training state between batches.
410. The [supervisor](scripts/apex_supervisor.py) starts a replacement from
     the most recent published checkpoint. It checks every repeated update
     against earlier attempts before publishing one trace.
411. [Failure tests](scripts/tests/test_apex_supervisor.py) cover incomplete
     writes, missing checkpoints, divergent updates and retry limits. The
     [payout experiment](examples/RL_APEX.md#学习进程退出后自动续训) stops the
     learner after update 149 and compares the [recovered trace](evidence/rl-apex/updates.txt)
     with the [uninterrupted run](evidence/rl-apex/supervised.txt).

## Batch CC — terminal gradients and steering corrections

412. [Bicycle pullbacks](core/src/vehicle.jl) propagate gradients from the last
     pose to every steering, speed and duration command. The [benchmark](benchmarks/bicycle_pullback.jl)
     checks 10,000 steps against saved Jacobians and measures allocation with
     and without a reusable output buffer.
413. The [drive lab](examples/DRIVE_LAB.md#只能修正一秒时哪一秒更有效) tests a
     bounded steering adjustment during each of eight one-second intervals.
     In the continuous turns with a +1° bias, changing just the second
     interval reduces endpoint error from 4.928 m to 0.230 m.
414. The [offline browser check](examples/check_drive_lab.py) integrates
     all 144 corrected drives independently. Across three modes it checks
     56,817 rows from 177 CSV downloads.

## Batch CD — choosing and checking regression coverage

415. The [suite selector](scripts/check_changes.py) compares a local Git
     revision to the working tree and includes both ends of renames. It
     combines project commands with known cross-module dependencies.
416. The [report checker](scripts/check_report.py) recomputes the affected
     suites from the current checkout and still verifies the entire input
     snapshot and test logs. The [viewer](docs/regression_viewer.html) can
     show the changed inputs, filter affected suites and flag omissions.

## Batch CE — resuming an interrupted Ape-X supervisor

417. The [run history](scripts/apex_run.py) tracks the checkpoint interval,
     learner inputs, attempt boundaries and digests for settled logs and
     checkpoints. A new supervisor preserves earlier logs and rechecks each
     repeated update, including work beyond the last complete checkpoint.
418. In the [Linux recovery experiment](examples/RL_APEX.md#在-linux-上中断监督脚本),
     the supervisor received SIGKILL after checkpoint 8 appeared. A separate
     invocation resumed the learner at update 129. The final 258 lines were
     byte-identical to both a fresh run and the [archived trace](evidence/rl-apex/updates.txt).
419. With automatic retries disabled, a separate invocation repeated
     updates 129 through 149 and matched all 21 digests. The
     [verification record](evidence/rl-apex/supervisor-resume.txt) covers both
     interruptions and compares the final trace to uninterrupted training.

## Batch CF — tracking a route after detecting a steering bias

420. [Bicycle pullbacks](core/README.md#同时考虑沿途误差) now accept a cost
     gradient at each pose, including the initial pose. In the
     [10,000-command benchmark](benchmarks/bicycle_pullback.jl) the warmed
     reverse pass with a reusable buffer allocated zero bytes on Julia 1.12.6.
421. The [drive lab](examples/DRIVE_LAB.md#发现偏差后如何回到原路线) freezes
     the part of the route already driven and adjusts future commands once
     per second. It compares the RMS position error against simply cancelling
     the bias from the same detection time.
422. The [offline check](examples/check_drive_lab.py) reconstructs both
     routes for all 72 detection scenarios. The four experiments together
     cover 249 downloads and 79,929 samples. Smaller position errors can
     still leave a [larger heading error](examples/DRIVE_LAB.md#位置更准时航向也更准吗).

## Batch CG — comparing offline suite times

423. The [report checker](scripts/check_report.py) identifies the slowest
     suites and pairs verified timings by suite name. A baseline never
     supplies missing results for the current run.
424. The [offline viewer](docs/regression_viewer.html) flags differences in
     inputs, counts and run settings. A [Firefox test](scripts/tests/test_check_report_viewer.py)
     checks sorting, missing evidence, older reports and reopening saved
     comparisons without network access.

## Batch CH — restarting a stalled Ape-X learner

425. The [Ape-X supervisor](scripts/apex_supervisor.py) now shares a progress
     timer with R2D2. The optional timeout counts complete, sequential
     update digests and allows a separate startup period for each attempt.
426. [The training log](evidence/rl-apex/stall.txt) records an intentional
     pause at update 149. After restarting at update 129, all 21 repeated
     updates matched the first attempt. The final trace matched all 258
     lines from uninterrupted training byte for byte.
427. A second [pause at update 128](examples/RL_APEX.md#学习进程不再更新时自动重启)
     occurred after the last digest of batch 8 but before its checkpoint
     was published. The learner resumed at update 65 from batch 4 and
     reproduced all 64 overlapping updates.

## Batch CI — steering adjustments with fewer trajectory evaluations

428. The [bounded solver](examples/drive_lab.jl) starts from a Gauss–Newton
     approximation and updates it with BFGS. Across the same 72 scenarios,
     the number of trajectory evaluations dropped from 5,310 in commit
     `8bc00a0` to 502. The count includes rejected trials. It does not
     measure time spent computing derivatives or solving linear systems.
429. The [numerical tests](examples/test_drive_lab.jl) perturb each remaining
     steering command by ±0.1° within its bounds. The [browser check](examples/check_drive_lab.py)
     also reconstructs the final heading. In [13 of 72 scenarios](examples/DRIVE_LAB.md#位置更准时航向也更准吗),
     a lower RMS position error came with a larger final heading error.

## Batch CJ — trading route accuracy for final heading

430. The [drive lab](examples/DRIVE_LAB.md#用多少位置误差换取更准的朝向)
     compares three steering objectives on each of 72 scenarios. The two
     additional objectives penalize the chord between heading vectors of
     length 2.7 m or 8 m. Both improved the final heading over calibration
     alone in all 72 cases, including the 13 where position-only tracking
     made the final heading worse.
431. The [solver](examples/drive_lab.jl) combines a terminal heading
     derivative with 320 position samples. The [browser](examples/drive_lab.html)
     reconstructs each new path from eight steering corrections. Its
     [offline test](examples/check_drive_lab.py) checks 393 downloads and
     compares position and heading errors independently.

## Batch CK — checking Ape-X records without starting Julia

432. The [read-only audit](scripts/apex_audit.py) checks attempt boundaries,
     repeated updates, checkpoint digests and the published trace under
     the supervisor's directory lock. It can compare an interrupted run
     to a reference prefix or require a complete result.
433. In the two [recovery runs](examples/RL_APEX.md#离线复核训练记录),
     21 and 64 overlapping updates matched respectively. Both final logs
     matched all 258 reference rows. No model state was deserialized.

## Batch CL — forecasting and reviewing CI shard assignments

434. The [planner](scripts/check_shards.py) compares round-robin and
     duration-balanced assignments with a configurable worker count per
     shard. It shares the runner's suite order and assignment rules.
435. [Replaying a plan](docs/OFFLINE_REGRESSION.md#用本次记录核对计划)
     requires a complete, verified set of shards. The planner holds each
     shard's original membership fixed and replaces the historical suite
     durations with the observed values to estimate the change.

## Batch CM — limiting changes between steering corrections

436. The [drive lab](examples/DRIVE_LAB.md#每次最多改变三度会怎样) can now limit
     each correction to within 3° of its predecessor, starting from zero.
     For each objective, 52 of the 72 original plans exceeded this limit.
     The [solver](examples/drive_lab.jl) fits the remaining commands jointly
     while keeping each correction within ±6°.
437. The [offline browser test](examples/check_drive_lab.py) reconstructs
     609 trajectories. It checks the 432 delayed recovery plans against a
     separate summary export and exercises three ways to rank the 72 pairs
     for a selected objective.

## Batch CN — reviewing Ape-X updates on another machine

438. The [audit command](scripts/apex_audit.py) exports a trace for review
     without the training directory. The [reader](scripts/apex_bundle.py)
     checks attempt boundaries, repeated updates and a reconstructed final
     log. An optional external digest identifies the expected file.
439. The two [complete traces](examples/RL_APEX.md#在另一台机器复核更新记录)
     matched all 258 reference rows. Interrupted copies matched the first
     149 and 128 updates respectively. Trace review cannot verify the
     contents of a checkpoint.

## Batch CO — choosing a CI plan within a time budget

440. The [planner](scripts/check_shards.py) estimates the peak duration of
     both strategies for every allowed shard count. It chooses the fewest
     shards that meet the target, then the shortest estimate. If no plan
     qualifies, it names the limiting factor and returns the fastest plan.
441. The [generated commands](docs/OFFLINE_REGRESSION.md#按资源预算选择分片数)
     preserve the selected suites and worker count. Each shard writes to a
     separate directory. A final command compares the completed run with
     the plan using the same historical report.

## Batch CP — editing and replaying steering corrections

442. The [offline drive lab](examples/DRIVE_LAB.md#手动调节和回放)
     keeps separate edits for each of 432 plans. Changing one correction
     can move later commands to keep adjacent changes within 3°. One
     undo restores the whole adjustment.
443. The [Julia replay command](examples/replay_drive.jl) reconstructs
     all 321 samples from the route and commands. In the [sample](evidence/drive-lab/manual.csv),
     reducing the first correction from 3° to 2° reduces terminal heading
     error from 5.81° to 2.61° but increases RMS position error from
     1.077 m to 1.233 m. Both the browser and Julia check the trajectory
     before accepting an imported plan.

## Batch CQ — comparing the coverage of Ape-X training logs

444. The [comparison command](scripts/apex_compare.py) checks each bundle,
     rejects duplicate files and groups the records at the first differing
     update or final report. It counts repeated observations within a
     single bundle only once.
445. The [four sample bundles](evidence/rl-apex/review) share 128 updates.
     The [coverage viewer](docs/apex_viewer.html) shows which records
     continue through updates 149 and 256. Two examples are interrupted
     copies of the other two runs.

## Batch CR — updating CI estimates from partial results

446. A [timing refresh](docs/OFFLINE_REGRESSION.md#用近期部分回归更新耗时)
     replaces the estimated durations of selected suites after verifying
     their recent reports and logs. Each updated entry records its source,
     earlier duration and changes in test conditions.
447. The [shard viewer](docs/shard_viewer.html) compares assignments.
     In a 33-suite forecast using two workers per shard, replacing four
     historical durations changed the recommendation for a 350-second
     target from three balanced shards to four.

## Batch CS — improving one steering command at a time

448. The [drive lab](examples/DRIVE_LAB.md#只改一秒能否改善手动方案)
     and [Julia replay](examples/replay_drive.jl) compare the current
     command with a quarter-degree grid. Both neighbours stay fixed.
     In the published sample, only the first editable second has a
     better candidate. Its gain is 0.1494 m², at the cost of an increase
     in absolute terminal heading error from 2.61° to 5.81°.
449. The [batch viewer](docs/drive_suggestions.html) checks the grid,
     objective and recommendation in each report. In a sweep over 432
     automatic plans and 144 manual variations, all 144 manual plans had
     a single edit that reduced the objective. Of these, 116 improved
     both position and heading. No automatic plan improved on this grid.

## Batch CT — tracing disagreements between pairs of Ape-X records

450. The [pair report](examples/RL_APEX.md#逐对核对中断与分歧)
     measures consecutive matching rows up to each pair's own first
     disagreement. The four published bundles and the reference yield
     three complete matches and seven prefix matches.
451. The [viewer](docs/apex_viewer.html) displays the original tokens
     at a disagreement. A changed update digest identifies the row.
     A changed payout line also shows field-level numerical deltas.

## Batch CU — planning shards from repeated observations

452. The [runner](scripts/check_all.py) tracks the published steering
     CSV, four Ape-X review bundles and their reference log. Changes to
     these fixtures select the suites that exercise them.
453. The [planner](docs/OFFLINE_REGRESSION.md#用多轮实测估计耗时和波动)
     verifies each historical measurement and rejects duplicate samples.
     With 70 observations across 33 suites, four balanced single-worker
     shards had a predicted peak of 611.86 s using per-suite medians and
     841.75 s using maxima. These estimates exclude scheduling overhead.

## Batch CV — selecting how many steering changes to keep

454. The [drive lab](examples/DRIVE_LAB.md#连续试算与停止条件) and
     [Julia replay](examples/replay_drive.jl) recheck all editable seconds
     after each accepted change, including the final one. A driver can
     preview any prefix and apply or undo it as one operation.
455. The [comparison page](docs/drive_suggestions.html) checks each
     recorded transition. Of 144 manual variations and the published
     sample, 75 still admitted an improvement after eight steps. With the
     cap raised to 32, all 75 reduced the objective further, while 19 of
     them increased terminal heading error relative to step eight.

## Batch CW — checking PushT coverage against poses

456. The [audit](examples/policy_audit.py) reconstructs the intersections
     of the moving and target T shapes at 13,420 steps. The maximum
     absolute difference from recorded coverage was below 5e-15.
457. The [paired viewer](docs/pusht_viewer.html) compares Julia episodes
     with upstream Python summaries for 50 seeds. Both reached the goal
     on the same 14 seeds. Only Julia has archived poses for playback.

## Batch CX — evaluating estimates on independent timings

458. The [holdout command](scripts/check_holdout.py) compares three
     estimates using the same shard membership, order and worker count.
     It rejects measurements already present in the history.
459. The [viewer](docs/holdout_viewer.html) separates peak error from
     mean absolute error across shards. On the four original shards in
     batch CU, the replay peak was 980.24 s. Per-suite medians predicted
     692.44 s on that fixed assignment. The earlier 611.86 s forecast
     used a different assignment optimized for the medians.

## Batch CY — contact duration and sampling phase

460. [Contact windows](traj/contact_windows.jl) enclose the complete set of
     contact times for a moving point and ball. Taking the union modulo
     the sampling period gives bounds on the chance of seeing at least
     one contact for a uniform initial phase.
461. The [motion lab](examples/MOTION_LAB.md) lets readers shift the
     sampling grid and export all 930 coverage estimates. In the two-pass
     example, 0.50402 s of contact gives only a 26.79% detection chance
     at a one-second interval because the phase windows overlap.
     The [interval comparison](docs/motion_coverage.html) reads this
     export to find the longest tested period meeting a detection target.

## Batch CZ — tighter distance bounds in longitudinal planning

462. [A* lookahead](astar/OPTIMIZATION_REPORT.md#位置区间重叠时的最小行驶距离)
     bounds travel from each shared starting position. Across five
     fixed tasks expansions fell from 4,553 to 2,428. Costs agreed
     with uniform-cost search on the same discrete action set.

## Batch DA — integrating through known jumps

463. [Piecewise fields](diffusion/OPTIMIZATION_REPORT.md#已知切换时刻的分段向量场)
     receive a segment index in chronological order. The two sides of
     a switch can use different slopes at exactly the same timestamp,
     including in reverse solves.
464. The automatic initial step in each segment can advance between
     adjacent floating-point times. [Checks](diffusion/test_adaptive.jl)
     also cover explicit step caps, rejections and the shared budget.

## Batch DB — vocabulary filtering with small top-k

465. The [sampler](dl/sampling.jl) keeps a bounded heap for eligible
     dense CPU inputs, then restores token order for probability filters
     and the random draw. [Standalone tests](dl/test_sampling.jl) use
     only the Julia standard library.
466. A [cached decoding benchmark](dl/OPTIMIZATION_REPORT.md#sampling-with-a-large-vocabulary)
     with four inputs and eight generated tokens each allocated
     4,751,992 bytes versus 63,878,008 with the earlier sampler. Both
     runs used the same one-layer Transformer and 16,384-token vocabulary.

## Batch DC — possession after a displaced grasp

467. [Physics replay](act/validation/check_recovery.py) records every
     score and left-only grip transition across 50 paired ACT trials.
     The [event reference](act/test/recovery_events.json) has 1,045 changes
     for 30,000 steps. The [offline audit](examples/policy_audit.py)
     checks their timing against archived controls, rewards and poses.
468. Use the [deadline viewer](docs/act_recovery.html) to inspect the
     difference between touching the goal and keeping the cube. With
     a second observation, all 50 episodes reached score 4 at step 271
     and completed a ten-step independent left grip at step 287.

## Batch DD — comparing restart criteria on matched trials

469. The [robotics lab](examples/ROBOTICS_LAB.md) rescores 120 matched
     pairs under two adjustable displacement limits. At starting point A,
     the original policy led by 13 to 11 under a 50 cm lateral threshold.
     Tightening it to 25 cm reversed the order to 6 versus 8.
470. Threshold sweeps and per-episode CSV files preserve the fixed
     progress and speed requirements, as well as incomplete trials.

## Batch DE — simultaneous success on six GridWorld layouts

471. The [budget study](examples/GRIDWORLD_BUDGET.md#六张地图同时达标要训练多久)
     aligns 19 scaled training budgets across six independently trained
     layouts. It compares first success with success at all remaining
     recorded checkpoints, a retrospective measure.
472. Follow a failing seed in the heat map to its route. With prioritized
     replay and the stepped learning rate, all 12 latest models first
     passed jointly at a base budget of 1,100. Only eight of those seeds
     stayed perfect through every later measurement.
473. [Change selection](scripts/check_changes.py) recognizes the five
     optional GridWorld browser checks and retains full coverage for
     unfamiliar viewer scripts.

## Batch DF — interpreting repeated regression runs

474. [Report history](docs/OFFLINE_REGRESSION.md#核对复跑结果与累计用时)
     distinguishes recovery on the same inputs from passing after an
     input change. Earlier attempts stay separate from acceptance counts.
475. The [viewer](docs/regression_viewer.html) shows earlier log status,
     input identity and elapsed time. In a nine-suite replay, seven jobs
     that previously passed accounted for 392.95 of 681.81 cumulative
     suite-seconds. Concurrent jobs can overlap.

## Batch DG — ACT gradients and interrupted training

476. [Compare every trainable component](act/GRADIENTS.md) of the Julia
     and PyTorch gradients on three chunks. The largest whole-gradient
     relative L2 error was 7.933e-5 across the three cases.
477. [AdamW](act/src/full_training.jl) checks the parameter set and both
     moments before writing. Two uninterrupted epochs and a restart after
     the first epoch produced identical weights and optimizer arrays on a
     one-demonstration run.

## Batch DH — separating the decoder from its readout

478. [Freeze the random features](act/TRAINING.md#冻结随机特征只拟合读出层)
     and fit the residual readout on 196 demonstrations. This supervised
     step fits 95.8% of the model parameters and reached 20 of 20 final holds.
479. [Follow five checkpoints](act/TRAINING.md#逐个检查点对照) across
     200 simulated episodes. Before the readout fit, validation error
     improved from epoch 40 to 120 while final holds fell from 19 to 17.
     The offline report pairs each seed and exports the two height traces.

## Batch DI — Walker speed and task score

480. [Pair the evaluation seeds](tdmpc2/SCRATCH.md#走得更快得分就更高吗)
     for residual PPO and transferred TD-MPC2. PPO was faster in both
     windows on all 120 starts. TD-MPC2 scored higher on six.
481. The [Walker viewer](docs/walker_viewer.html) can raise both speed
     thresholds, inspect each reversal and export the filtered pairs
     while retaining the original walking labels.

## Batch DJ — selecting suites for a retry

482. [Plan a retry](docs/OFFLINE_REGRESSION.md#从多份报告生成补跑命令)
     using the newest result per suite. The plan accounts for missing
     coverage and stale inputs, and includes a command to verify the union.
483. Request a second pass after recovery on the same inputs. A two-suite
     exercise with a deliberate timeout selected only the affected suite
     and cleared the recommendation after its second independent pass.

## Batch DK — full-size ACT and sustained handoff

484. [Compare five ways to produce actions](act/READOUTS.md) at updates
     30 and 90 on 24 paired starts. Phase-specific readouts reached the
     official target on four and five starts respectively. Three ended
     with a stable hold in each run, with only one start in common.
485. Rebuild the comparison offline, or replay all 72,000 controls in Gym
     ALOHA and export contact intervals. Resuming at update 30 reproduced
     the uninterrupted run's weights and optimizer state bit for bit.

## Batch DL — compact ACT with fewer demonstrations

486. [Vary the demonstration grid](act/DEMO_COVERAGE.md) while holding
     the number of full-batch updates fixed. With 16 demonstrations,
     training before the readout fit raised final holds from 9 to 14
     on 16 paired starts. Six starts gained a hold and one lost it.

## Batch DM — sustained PushT overlap

487. [Measure consecutive overlap](pusht/README.md#首次触及与连续保持)
     across 50 archived Julia episodes. Thirty-six exceeded 90% overlap,
     18 did so for ten consecutive steps and six did so throughout their
     final ten recorded steps. The viewer flags early stops.

## Batch DN — reviewing regression retries

488. [Inspect a retry plan offline](docs/OFFLINE_REGRESSION.md#在离线报告里核对补测清单).
     Review required reruns and optional confirmations separately,
     filter by cause, export the selected rows and check the commands
     against the saved suite list before rerunning.
