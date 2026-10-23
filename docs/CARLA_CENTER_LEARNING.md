# Paired bounded center-driving learning protocol

The clean center-v3 teacher cohort passes6/6strict goals with full footprint and
state readiness. Use only that passed cohort and legal old TRAIN teacher sources;
failed cohorts are not selected into learning. This tests practical data-pool
replacement under equal compute,not a unique causal explanation of prior errors.

Freeze512unique images/arm,left256/right256. Control samples old legal teacher
episodes25/27/28/29 (excluding usedDEV26/30);fresh samples all6new successful
TRAIN episodes. Within each side allocate equal episode quotas and uniformly
spaced temporal indices,no target/error/cherry-picking or duplicate frames.
Check exact RGB/tensor and episode isolation from used96DEV and24policyDEV;
future scenarios are definitions only,no future images exist during training.
Record remaining weather/speed/state/episode distribution confounds explicitly.

Both arms deep-copy the same frozen new_six diagnostic checkpoint. Same original
rawRGB CNN,static desired targets,loss,Adam(.0003),batch64,noaugmentation.
Shared seed1006001 and slot permutations;lockstep paired updates,<=800each or
180seconds shared optimization loop,at most51200exposures/arm. Stop only at
paired boundary,not on development loss. New independent Adam states,not
restored historical optimizer. Verify actual first-conv gradients/weight change,
unchanged original checkpoint,and exact save/load parameter/output roundtrip.
Training error alone never establishes driving. No hyperparameter/seed search.

Before optimization freeze development and new test catalogs. Development:
left/right originalTRAIN directions,offsets[-.075,.025,.075],zero yaw,nominal
3.5m with bounded landing/full-footprint gate,six seeds1006101–1006106,teacher
only during declared preparation,actual frozen Julia model controls main<=200.
Same cases/seeds/budget for both arms. Need6/6strict normal goals and zero safety
events. Choose fresh if it passes,else control if it passes,else stop this study
without heldout/tuning/additional updates.

If normal development passes,freeze that candidate's exact weights and run full
36-reset paired normal/black/frozen/shuffle/speed-only/fixed development modes.
Require normal6/6again,both sides completing routes>=maxsimple+.20,and each
visual ablation <=1/3goals per side. Only then release the already predefined
new test:offsets[-.12,-.04,.08],zero yaw,two reset repeats per condition,new
seeds1007101–1007112,all six modes72resets. No old heldout set is read or reused;
no test-led model/data changes. Final stability would remain limited to these
known roads,fixed weather,empty traffic and artificial prepared startup.

All original success/failure evidence and single-road9/9model remain untouched.
ExistingCARLA/Epic/taskloopback only;whole task evidence+owned runtime <=2GiB,
free>=15GiB;no downloads/paid resources,push,upload or real-vehicle deployment.

## Actual paired training

Frozen contract `acb076c326f9726c28eaddca65fede89f73d7e018a744361ee906a2a494f2087`.
Both arms completed800updates/51200exposures in34.70s shared optimization loop,
identical initial parameters/slot order/exposure. Control4episodes,fresh6,
left/right256each;negative/positive targets217/228vs228/225,mean speeds
2.5145vs2.7616m/s. These remaining distributions prevent unique causal attribution.

Control/fresh first-conv gradient norm .011493/.339774,conv weight changes
.161328/.139892. Train steerMAE .007246/.008095,max .036971/.056303,
driveMAE .038519/.011525,wrongsign0/0. Both checkpoint parameter/output
roundtrips exact,original initialization unchanged. Fresh Adam states were used,
no historical optimizer restoration. No additional fit/seed/hyperparameter search.
These are training results only;actual policy driving has not been assessed
as part of the optimization. Subsequent fixed development screening determines
whether either arm may advance. No old heldout was read or any artifact uploaded.
