# Center-driving TRAIN teacher quality gate

The24-policy pilot failed and four followups show lane events were detected in
main without callback lag,including teacher failures. Do not retrain blindly
from the same difficult positive-offset starts. Establish a center-driving
curriculum and validate full vehicle occupancy during artificial initialization.

Freeze6new TRAIN teacher resets: left/right originalTRAIN road13 directions,
three offset/yaw pairs(-.10m,-1deg),(0,0),(.10m,1deg),nominal arc2.5m,
order seed976000/reset identities976101–976106. New center readiness profile
requires cte[-.15,.15],heading[-.03,.03]rad,original speed[2.75,3.25],same
pose/progress/assigned-heading limits and3free captures. Both physical bottom
bounding-box corners and CARLA0.9.16lane-detector yaw-only corners must all
project inside expectedOpenDRIVE road/lane without projection-to-road. This is
a conservative initialization check,not a collision proof; map overlaps may
still limit interpretation. All footprint/map data remains teacher/evaluator
only,never a policy feature. Original recovery profile and old results unchanged.

The [officialAPI](https://carla.readthedocs.io/en/0.9.16/python_api/) provides
world bounding-box vertices and exact-location waypoint checks. The
[0.9.16native lane detector](https://github.com/carla-simulator/carla/blob/0.9.16/LibCarla/source/carla/client/LaneInvasionSensor.cpp)
uses four bounding-box corners with yaw-only rotation. Record both geometries
and the native model3box. Apply that same asset box to the four old normal ready
transforms for a declared retrospective geometry check,without rewriting old
scores or assuming that body-center cte proves whole-vehicle containment.

Preparation<=32ticks;main teacher<=200steps/reset. Teacher acts from current
RGB-source state; query raw/static desired and rate-limited recommendation
before submitting the actual teacher command,then capture new real RGB.
Save both target types and actual action separately;no cached native command is
used as a label. These are fresh TRAIN observations,not copied development or
heldout frames. No model inference/training in this collector.

Quality gate:ALL6teacher goal successes,zero collisions,lane or other safety
failures. Otherwise stop this version,no learning/no extrareset. If quality
passes,next freeze a separate bounded learning protocol/actual manifests before
optimization or policy validation. Teacher successes are not policy successes.
All failures/partial trajectories are retained; do not select only successful
episodes after looking. <=1200source observations;existing officialCARLA/Epic,
task-owned loopback,<=2GiBnew space,>=15GiBremaining,alwayscleanup,no uploads,
push,model replacement or heldout evaluation.

## Actual v1 result:4/6teacher-quality gate,learning stopped

Contract `ba4967d287b51a01916dbc8eeeccb401534ad4cada6dcee33b5209db22c4f97f`.
6resets,4ready/4strict teacher goals (left3/3,right1/3);right offset/yaw
(-.10,-1deg) and(.10,+1deg) never became ready by32prep ticks,so main0for
both. No collisions/lane events across all6. Overall gate4/6fails;the620fresh
TRAIN source observations remain unoptimized. 955real captures=168warmup+
167prep+620teacher feedback,0model forwards/training/heldout. Resources cleaned.

For failed right episodes,early free captures still had a footprint corner
outside expected lane;later readiness was lost across piecewise reference
tangent changes and speed/heading/cte bounds. No threshold was loosened or
partial success selected as a passing dataset. The source at2.5m leaves the
rear box corner near the route entry while heading is being perturbed.

Native model3box extent is(2.395890,1.081725,.743830)m,center offset
(.029220,~0,.735861)m. Applied to the recorded old normal ready poses,the
two left cases each have one physical corner and one detector-style corner
outside any driving lane;both right cases are fully in lane. This is a declared
same-asset retrospective geometry check,not an old native box measurement or
proof of every lane event's unique cause. It supports adding whole-vehicle
initialization validity rather than diagnosing left failures solely as learning.

Next separately frozen curriculum version uses zero initial heading perturbation
and moves nominal preparation progress to3.5m,retaining three lateral offsets
and all original center readiness/safety/goal thresholds. This changes the
initialization task,not the v1 score;it cannot certify heading recovery. No
automatic training before its own6/6quality gate.
