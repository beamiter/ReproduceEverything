# State preparation v2: time allocation only

Frozen after v1 commit `7d509caed709fcacc25e46cdd8b398bf014a8c59` failed:
all four natural roll-ins reached only 2.294271 m/s at preparation tick16.
The v1 result and its original contract/source/data remain immutable.

Hypothesis: the reserved natural roll-in duration was insufficient. This is not
a claim that the old one-shot velocity failure was caused by a particular gear,
brake or tire mechanism. Test **one change only**: preparation cap32 instead20,
roll-in deadline28 instead16, still reserving4 ticks for one artificial anchor
and three free measured ready captures. Speed target3, original throttle/brake
and steering limits, manualgear1 roll-in, single reanchor algorithm, automatic
teacher verification, all state/pair thresholds, weather/camera/physics are
unchanged. In particular, no higher velocity request or repeated clamp.

Before execution freeze four independent resets with seeds944001–944004, same
fixed order/cells as v1, at most32 preparation ticks each plus28 brake-held
warmup. Zero models, training or main steps. Need all4 ready and all4 nuisance
pairs/native checks to pass. If unsuccessful preserve every failure and stop
this version, without extra resets or changing criteria. Three free ticks still
must satisfy original measured speed/pose/progress/heading bounds. If successful
freeze a separate 12-case retest before any model shadow inference. Teacher
driving never counts as policy driving.

The time budget was changed under the user's explicit instruction to continue
with separately frozen, bounded versions after failure. It is not a retrospective
extension of v1. A longer preparation pass could show this particular recipe is
viable; it could not uniquely attribute the old velocity loss or establish policy
recovery. Failed pairing or the artificial anchor could still prevent acceptance.

Use the existing official image, Epic renderer, loopback25200/25201 and a new
task-scoped container; <=2GiB new space and >=15GiB remaining, no downloads,
publication, upload or replacement of any model. Invocation:

```sh
python3 e2e/carla/ready_experiment.py --action freeze --version v2 --output ../carla-ready-evidence/run-v2 --road ../carla-road-evidence/run-v1/train-catalog.json --client ../carla-client
python3 e2e/carla/ready_experiment.py --action run --output ../carla-ready-evidence/run-v2
```

## Actual calibration result

The separately frozen v2 contract hash is
`d5b4e89daf7fa0e0af7dd119b0adc22a53ab65d576b0d55bf3ba9ebfa3b4278e`.
All four resets passed at preparation tick25 (<=32): natural roll-in reached
two qualifying speeds at tick21, one artificial reanchor at22, three free
automatic-teacher ready captures at23–25. Final speeds, fixed case order:
2.829573,2.824058,2.831088,2.834547 m/s. Both stage and both heading nuisance
pairs passed their unchanged thresholds, along with all native checks.

There were212 real camera captures=112warmup+100preparation,100 readiness replay
ticks,zero main steps/model forwards/training/heldout tests. Weather drift0;
actor0,settings/weather restored and the owned container removed. Sampled peak
accounted space145361962bytes (~138.63MiB); remaining202753208320bytes.
The original v1 failure is unchanged. This establishes feasibility of this
explicitly artificial preparation recipe with the larger time allocation; it
does not prove the old gear/friction cause, policy hypothesis or driving success.
The separate12-case shadow retest is permitted only after freezing its own
protocol. No extra calibration reset was performed.
