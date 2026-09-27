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
