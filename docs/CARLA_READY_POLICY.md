# Ready-gated real Julia policy control pilot

The preparation calibration is solved for the explicit v2 recipe, but the12-case
teacher/shadow retest still misses the >=3negative-target primary count. Stop
chasing that count: this next bounded stage tests actual camera-policy-control
feedback. No model is trained or changed. Use the frozen `new_six` diagnostic
candidate; the successful single-road9/9 model is untouched.

Freeze24resets before execution: left/right originalTRAIN road13 directions,
two **new development initial conditions** (nominal progress5.7/6.7m,
offset+.68/+.72m,yaw-4/-2.5degrees), six modes per case: normal,black,frozen,
per-frame spatial shuffle,speed-only and fixed(.0steer,.2throttle). Pair same
case/seed across modes, fixed shuffled order956000,case seeds956101–956104.
No old heldout or blind test is used; these are hypothesis-driven development
conditions on known roads. One normal repetition per condition is insufficient
to certify stability under rendering variation; later repeated tests require
a separately frozen successful development gate.

Each independent reset uses <=32preparation ticks with explicit teacher/artificial
initialization, then a frame-aligned measured readiness handshake. Failedready
episodes retain zero main steps and count as failures. After handoff the Python
sidecar enters inference mode, emits zero teacher labels, rejects teacher queries
and implicit teacherSTEP, and accepts only explicit finite Julia control tuples.
Native actuator limits/rate clipping remain. Main control receives **only RGB,
measured speed and the catalog's original command2**, retained for both road
directions; this does not demonstrate navigation branch selection. Map/pose/
teacher truth is confined to preparation, safety termination and scoring.

Each main step runs the real CNN (except declared simple controls), submits its
steer/throttle/brake, ticks physics and acquires a new real RGB frame. There is
no teacher correction after readiness. Save original sensorBGRA/RGB,actual
Float32 model tensor,raw outputs,requested/applied controls and next snapshot.
Black/frozen/shuffle are applied before the actual encoder; no inverse transform
or model bypass. Separate offline all-actual-input replay only verifies the
recorded computations; it does not replace live evaluation.

Keep strict goal progress/distance,center/heading,recovery hold,collision,
lane-invasion and20degree safety conditions. Pilot acceptance needs all4normal
goal successes with no safety events,normal mean route completion beating both
simple controls by>=.20 on each side,and each visual ablation <=2/4successes;
all paired readiness nuisance limits must pass. Report every episode,per-side
denominators,route progress/errors/recovery/steer stability/latency and failures.
No total-distance or speed integration success shortcut. Success here would
still not be cross-road/map generalization or final repeated heldout certification.

Budget24resets,<=200main steps plus<=32prep/reset,<=4800main steps,
<=3200online model forwards,<=6240camera captures; one batch model replay
within2e-6. Existing officialCARLA0.9.16/Epic/loopback/task-owned container,
<=2GiBnew space,>=15GiBremaining,no downloads or paid resources. No training,
heldout,model replacement,push or cloud upload. All videos/frames remain local.
Stop this frozen stage after24outcomes without choosing new seeds or best runs.

## Actual24-reset result: genuine actuation, development gate failed

Contract `bd1f9202b41ddd5756872fc7a5efadc80c08b58c31090e33309c17d907c55e71`.
All24resets were ready at25preparation ticks,20/20normal-vs-control preparation
pairs passed. There were587real main actions/feedback captures,520online
model forwards,1859camera captures=672warmup+600prep+587main. Teacher actions
in main0. Native rawBGRA/RGB/input tensor/context/request/limited submission/
next snapshot audits passed; actual Float32 policy inputs were saved. One
520-input batch replay matched within1.86265e-7; parameters/checkpoint unchanged.
Black was zero, frozen retained its first ready image, shuffle changed the
actual encoded input and preserved pixels; no preprocessing undo was present.

| mode | left goal success | right goal success | safety failures left/right | timeouts left/right |
| --- | ---: | ---: | ---: | ---: |
| normal | 0/2 | 0/2 | 2/2 | 0/0 |
| black | 0/2 | 0/2 | 2/0 | 0/2 |
| frozen | 0/2 | 0/2 | 2/2 | 0/0 |
| shuffle | 0/2 | 0/2 | 2/2 | 0/0 |
| speed-only | 0/2 | 0/2 | 2/2 | 0/0 |
| fixed | 0/2 | 0/2 | 2/2 | 0/0 |

Normal left cases terminated on lane events at4/5main ticks; normal right
terminated on20degree heading at10/12ticks. Every left mode incurred lane
events; whether initialization/sensor history contributes is unresolved because
this version logged event counts but not the native event frame arrays. Do not
attribute the entire left failure uniquely to the model. Right normal mean
route completion.3984 did not beat fixed.4140 or speed-only.4147; black.4016
instead nearly stopped and timed out. Zero collisions for all24does not conceal
these failures. Shuffle mean right completion.4638 is still safety failure,
not visual dependence or driving success. All metrics and failed episodes remain.

Native weather drift0,camera-mount matrix max error1.8044e-6. Sampled peak
accounted new space201478948bytes(~192.15MiB),remaining202612183040bytes;
owned actors/container released and settings/weather restored. No training,
test-set tuning,model replacement,push or upload occurred. These are24known-road
development trials,not cross-road generalization or repeated heldout success.
The next bounded step checks event timestamps/initialization contribution before
using these failures to justify learning changes. Original results stay intact.
