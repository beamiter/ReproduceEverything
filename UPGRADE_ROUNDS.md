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

21. **A* longitudinal search module.** Pluto notebook `a_star_search.jl`
    extracted to `astar/astar_final.jl` (`JuliaFunAStar`). Fixed `Node`
    equality-via-hash and missing acceleration in the hash; lattice open/closed
    sets use `SearchKey`; `SearchLimits` validates discretization; `search_path`
    is side-effect free with an expansion budget. Root file is a shim.
22. **Sinusoidal time embedding module.** Pluto demo `time_embedding_demo.jl`
    extracted to `embedding/embedding_final.jl` (`JuliaFunEmbedding`). Fixed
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

`runtests.jl` (bicycle) on Julia 1.12:

```bash
julia --startup-file=no --compiled-modules=existing --project=. runtests.jl
julia --startup-file=no run_module_tests.jl
```

The `--compiled-modules=existing` workaround remains necessary because the
current upstream RobotDynamics/Altro versions emit Julia 1.12 precompile
compatibility failures; source loading and the headless suite still work.
