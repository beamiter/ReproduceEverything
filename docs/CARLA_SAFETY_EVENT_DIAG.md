# Four-reset lane event frame diagnostic

After commit `a24fbca920310ec5bfd74a19c7ac52069f84aa69` the real frozen policy
fails left in4–5steps, but all other modes fail similarly. Before attributing
this to learning, record native lane event frame arrays alongside each captured
world frame (after metrics), preserving callback arrival vs event time. This
is added telemetry only: no sensor recreation,clearing,physical or scoring
change. Original24results remain immutable.

Freeze exactly4resets: the same used development left_a/left_b conditions,
teacher vs speed-only, paired identities966101/966102,orderleft_a teacher,
left_b speed,left_b teacher,left_a speed. Same v2 preparation<=32ticks,
then<=8main steps. Zero model inference/training; not blind testing or driving
improvement. Preserve ready,anchor,source/action/next frame,all event frame IDs,
first observed frame and actual lane ID/width/nearest reference for analysis
only. Map truth never controls speed-only (own speed regulator,steer0).

An event.frame<=ready frame supports a preparation detection observed late;
event.frame>ready locates detection in main,without proving unique physical
origin or excluding sensor-history effects. Report no-event cases too. Do not
infer cause from a single episode or clear a real event to pass. No extra reset
or changed threshold this version. Existing officialCARLA/Epic,loopback,
task-owned runtime,<=2GiBnew space,>=15GiBfree,alwayscleanup,no uploads/push.

## Result

Contract `5b046aa8ca729e1250f7b7e8d329493c9b28443e2c1281f7c4964733299f6499`.
All4ready,18main teacher/simple-control actions,230real captures,zero model
forwards/training. Teacher left_a/left_b hit lane events at main5,speed-only
atmain4. Event frame equals first observed world frame in all4 (lag0),and
each event.frame is strictly after ready. Thus these cases do not support a
preparation event callback arriving late. The teacher also fails,so this cannot
be attributed uniquely to the learned policy. Nearest driving lane at ready is
road13/lane+1,width4m;body-center offset alone does not establish whole-vehicle
containment or identify which marking the sensor crosses.

The [official0.9.16 sensor reference](https://carla.readthedocs.io/en/0.9.16/ref_sensors/#lane-invasion-detector)
states that this client-side detector uses OpenDRIVE and the span between
wheels,with possible map discrepancies. Event time identifies the detection
tick,not a unique physical origin. No sensor clearing,recreation,scoring change
or old-result rewriting was performed. Native input hashes,frame alignment,
event arrays and actor/settings/weather cleanup passed. Peak accounted
145832555bytes,remaining202597179392bytes. Further work should establish a
valid center-driving demonstration and full footprint initialization rather
than train from these failed recovery starts.
