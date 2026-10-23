# Center curriculum v2, separate six-reset quality gate

After v1 commit36f9adc06d9120e3453e6b737ffa80f0ea1a6fb2,4/6teacher goals
passed;the two others failed preparation. Keep that failure and its620samples
unoptimized. Do not lower state/safety thresholds or select only successes.

This is a deliberately simpler **center-driving task**,not a single-factor
causal experiment or proof of recovery:zero initial heading perturbation for
all6,new nominal arc3.5m rather than2.5m so the rear footprint is already
within the route during the three free ready observations. Retain offsets
-.10/0/+.10m on both originalTRAIN directions,order976000,newidentities
986101–986106. Same speed3 target and measured[2.75,3.25],cte[-.15,.15],
heading[-.03,.03],full physical/native-detector corner checks,pose/progress
limits,3free captures,<=32prep/200main,strict lane/collision/goal criteria.
Both initialization changes are declared;any improvement cannot be attributed
uniquely to one,and it does not certify initial heading recovery.

All6must be ready and reach strict teacher goals,zero safety events. Otherwise
stop this version without learning or extrareset. Labels are fresh current-state
TRAIN raw/static/rate-limited teacher targets plus actual controls,not DEV frames.
No model inference/optimization/heldout here. Only a full quality pass allows
freezing a subsequent actual-data manifest and bounded learning/validation
protocol. ExistingCARLA/Epic,taskloopback,<=2GiBnew space,>=15GiBfree,cleanup,
no push/upload/replacement or paid resource. Old evidence remains unchanged.

## Result:deterministic left landing configuration bug,3/6gate failed

Contract `3e20d066efd0e570ae3d04411c9fea277db451e89999cea65fde7d17377b2bb1`.
6resets;right3/3ready and strict teacher goals,left0/3ready. 331teacher
source observations,670native captures(168warmup+171prep+331main),no
collisions/lane events,model forwards/training/heldout0. Resources released.

All left nominal3.5m placements selected segment-end-minus.05=3.840288887m,
outside the frozen early progress upper3.8m. First two freecaptures at3.5555/
3.6975m passed everycondition;third at3.8379–3.8395failed only progress,so
three consecutive ready captures could not be established. Subsequent drift
does not supersede this deterministic planning mismatch. Right planned landing
is below3.8and succeeds. No cases or thresholds changed during this version.

Next minimal fix constrains planned landing to the already declared progress
interval with a.05m safety margin (left3.75m),while retaining all measured
gate/safety rules. Unit-test the invalid segment-end configuration;freeze a
new six-reset version before rerunning. This fixes planning validity,not policy
learning;the v2cohort remains failed and unoptimized.
