# Center curriculum v3: planned landing inside measured progress contract

v2commit8f75a9cb0d944a376e89d4da0b96985b5d2cfa60exposed a deterministic
bug:segment-end-minus.05placed left at3.840288887m outside fixed upper3.8m.
First two free frames passed;third failed only progress. Preserve v2's3/6failure
and331unoptimized samples.

Single planning fix:bounded_landing caps the landing at min(segment_end-.05,
declared_progress_upper-.05),and rejects if no legal point remains in that
segment/window. Left target becomes3.75m,right unchanged. All measured
speed/cte/heading/pose/progress/full-footprint/three-free/safety/goal rules,
nominal3.5m,zero yaw,lateral offsets and original physical/camera settings
remain v2's. No threshold relaxation or extra velocity. Unit-test old invalid
segment and capped result. This is an initialization validity fix,not learning.

Freeze6new resets,order976000,identities996101–996106,<=32prep+200main,
teacher only,0model inference/optimization/heldout. Need ALL6strict teacher
goals without collisions,lane/safety events. Otherwise stop this version,retain
every failure,no automatic training. No v1/v2successful subset is substituted.
If quality passes,freeze a separate bounded learning protocol and data hashes
before any optimization/development validation. Source and actual-control
label alignment remains explicit. ExistingCARLA/Epic/taskloopback,whole task
evidence+container+20MiBreserve<=2GiB,free>=15GiB,cleanup,no uploads/push.

## Actual result:quality gate passed,not policy success

Contract `1174a9678786d002109414d1869e30a1a4ff71378fa09d1bb5c9e0b1e330755f`.
ALL6ready at25prep ticks and strict teacher goals,left3/3,right3/3,zero lane,
collision or other safety events. Main steps left160/160/159,right110/110/111:
810source observations,1128native captures=168warmup+150prep+810main.
Raw/static/rate-limited teacher and actual controls aligned;all failures of
previous versions remain untouched. Model inference/training/heldout0.

No early progress threshold was changed;left planned landing3.75is inside the
original[1.8,3.8]. The whole-task monitored peak336471896bytes(~320.88MiB),
including earlier task evidence/current container/log reserve,remaining
202430390272bytes. Actors/container cleaned and settings/weather restored.
This establishes a clean center-driving TRAIN teacher source,not autonomous
policy ability,heading recovery or cross-road generalization. Subsequent
learning must freeze actual hashes/manifests,budget and independent development
initial conditions before optimization;the successful single-road model stays.
