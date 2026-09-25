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

## Batch B — module extractions (rounds 21+)

21. **A* longitudinal search module.** Pluto notebook `a_star_search.jl`
    (algorithm + `@show`/`@bind` + embedded Manifest) extracted to
    `astar/astar_final.jl` (`JuliaFunAStar`). Fixed `Node` equality-via-hash
    and missing acceleration in the hash; lattice open/closed sets use
    `SearchKey`; `SearchLimits` validates discretization; `search_path` is
    side-effect free with an expansion budget. Root file is a shim.
22. **Sinusoidal time embedding module.** Pluto demo `time_embedding_demo.jl`
    extracted to `embedding/embedding_final.jl` (`JuliaFunEmbedding`). Fixed
    `emb_dim=2` divide-by-zero in the frequency schedule; require even
    `emb_dim`; vector/(1,N) APIs with finite checks; no plot side effects.
23. **Diffusion pure kernels (slice 1).** `diffusion/diffusion_final.jl`
    (`JuliaFunDiffusion`) extracts RF interpolate / target velocity /
    smoothness / Euler integrate without Flux/CUDA/Plots. Closed the
    `rectified_flow_gpu.jl` dead-code bug where `λ_smooth` was unreachable
    after an early `return loss_flow`. Reuses `JuliaFunEmbedding`.
24. **Diffusion Flux-free vector field.** Added `DenseLayer` + conditioned
    `FlowVectorField` MLP (notebook `vθ(xt,t,x0,xf)` shape) so objectives and
    Euler sampling are end-to-end testable without Flux/CUDA.
25. **TOTG SOTA leap (traj).** Closed-form rest-to-rest; Ruckig geometric
    `SyncPhase` straight-line multi-DoF; TopiCo interception; order reduction
    via `J=±Inf`; blocked-horizon sync expansion; `stress_random_totg` harness.
    See `traj/OPTIMIZATION_REPORT.md`.
26. **Diffusion SGD train step.** `rf_train_step!` — manual backprop through
    swish/`DenseLayer` for one RF MSE (+ optional smoothness) update without
    Flux/Zygote; regression asserts average loss drops over a short run.
27. **Diffusion `rf_train!` + module test harness.** Multi-epoch trainer with
    optional `patience` early-stop; root `run_module_tests.jl` runs
    astar/embedding/diffusion headless suites.
28. **A* path timeseries export.** `path_timeseries(path)` returns `(t,s,v,a,j)`
    column vectors for logging/plotting without pulling Plots into the core.

### Session close (9h window)

The continuous-upgrade loop for this batch stopped at the scheduled deadline
`2026-09-25T08:57:52+08:00`.  Batch B landed modules under `astar/`,
`embedding/`, and `diffusion/`, plus the traj SOTA leap (round 25) and the
headless harness `run_module_tests.jl`.  Pluto train notebooks under
`diffusion/` remain for interactive GPU work; further cleanup can resume in a
later batch.
26. **TOTG SOTA hardening.** Multi-start extremal Newton + rest-bridge recovery;
    fixed stress harness (rest vs general); `safe_newton_root`,
    `duration_discretize`, `blocked_duration_intervals`; rest-to-rest stress ≥98%.

`runtests.jl` contains hand-derived dynamics/constraint values, independent
finite-difference Jacobians for every custom family, return/in-place checks,
extreme/tiny geometry regressions, and valid/invalid problem construction.  Run
it on the current Julia 1.12 dependency line with:

```bash
julia --startup-file=no --compiled-modules=existing --project=. runtests.jl
```

`astar` suite:

```bash
julia --project=astar astar/astar_final_test.jl
```

`embedding` suite:

```bash
julia --project=embedding embedding/embedding_final_test.jl
```

`diffusion` kernel suite:

```bash
julia --project=diffusion diffusion/diffusion_final_test.jl
```

The `--compiled-modules=existing` workaround remains necessary because the
current upstream RobotDynamics/Altro versions emit Julia 1.12 precompile
compatibility failures; source loading and the headless suite still work.
