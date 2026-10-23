# Ready-gated fixed-weather shadow retest

Release depends on the separately frozen v2 calibration: four measured-ready
resets and all four nuisance pairs/native checks passed, at25 preparation ticks
per reset. v1's0/4 and the earlier0/12 target hits are unchanged. This is another
hypothesis-driven development diagnostic, not an independent heldout test.

Before execution freeze the original12factor cells (early/late x nonnegative/
negative heading x offsets.66/.70/.74), fresh reset identities935001–935012,
order seed935000. Keep same originalTRAIN route, weather321012, formal camera,
Epic and physical settings. Use the successful preparation method unchanged:
<=32preparation ticks,rollin deadline28,one explicit artificial reanchor,three
free real measured ready captures. Failedready resets retain zero main steps
and zero inference; no replacement resets. All12 outcomes are retained.

After ready, original teacher actually drives <=100main steps/reset; two frozen
matched candidates only see RGB, measured speed and navigation for shadow
predictions. Native route truth remains teacher/evaluation only. No policy
control command is accepted. The preparation-status handshake is frame aligned,
the main label/step APIs are fail-closed, and original nonzero previous steering
is retained rather than reset before main labels. Main image/action/feedback
must advance exactly one synchronous frame. No recorded image replay is used
in live execution.

The original primary first10source observations and all state bounds/negative
desired threshold-.02/rawpositive>0/obviouspositive>.05/consecutive3criteria
are unchanged. Each of three late-negative episodes needs>=3qualified primary
sources. Report all per-episode misses, signed/obvious counts, magnitude and
duration. Secondary all-trajectory numbers cannot replace the primary criterion.
All12 stage/heading pair residuals are retained; matching does not remove the
remaining location/curvature and asymmetric heading confounds or render history.

Budget:12resets,<=32prep+100main/reset,<=1200source observations/2400online
single-frame forwards/1920camera captures; at most one all-source batch replay
per model, tolerance2e-6 with identical actual input/context hashes. No training,
gradient experiment, heldout or model replacement. Native stage<=1800seconds,
offline stages<=600seconds; new space<=2GiB,remaining>=15GiB,existing official
image/runtime only. Empty traffic/green lights, no compliance claim.

Use `ready_retest_experiment.py --action freeze` with the old frozen probe root,
passed v2 calibration root and original road/matched/client/Julia paths. Run
once with `--action run --output <new frozen root>`. Every original failure and
source snapshot is preserved. Native audit replays preparation gates from real
pose/velocity logs before scoring shadows; output predictions are separately
replayed offline. Teacher/shadow outcomes are never autonomous policy success.

## Actual result

Contract SHA-256 `090163ac7334fd91110341e0b46920b5b48367507cd87ff53ca1f061ad197dbc`.
All12resets became ready at25preparation ticks, and all12nuisance pairs passed.
669teacher source observations,1338online shadow forwards,1305real captures
(336warmup+300prep+669main feedback). Native frame/label/control/3D/configuration
audit and300preparation gate replay ticks passed. Separate all-source model
replay used two batch forwards, maximum raw output deltas2.5332e-7/1.7881e-7
(below2e-6), with exact source tensor/context hashes and unchanged parameters.

Both primary decisions remain `insufficient_target_coverage`: there are34state
qualified and27joint state/negative-target sources across all12episodes.
Each late-negative episode has3state-qualified but only2negative-target sources,
short of the frozen minimum3. Neither model predicts positive on those6late
negative sources; this limited observation cannot be promoted to the formal
counterevidence decision. Old model has2small positive predictions on one early
negative episode, neither above.05; new has0there. All failures/misses retained.

Teacher alone reached the goal in6/6late episodes;6/6early episodes terminated
on the unchanged20degree heading safety rule, with zero collisions/lane events.
These are teacher outcomes, never policy successes. The method fixes measured
preparation/pairing but does not establish reliable tracking from all states or
the hypothesized unique model failure mechanism. No further attempt was added
to reach3qualified sources; next work moves to bounded policy-actuated
development evaluation rather than chasing the shadow count.

Sampled peak accounted new space172223310bytes(~164.24MiB), remaining
202701348864bytes; owned container/actors released and settings/weather restored.
No training/heldout/publication/upload or model replacement. Full unfiltered
episode, latency, magnitude and pair records stay local under
`../carla-ready-evidence/retest-v2/`.
