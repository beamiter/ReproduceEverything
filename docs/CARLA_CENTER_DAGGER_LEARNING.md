# One bounded learner-state supervision comparison

This is a separate study after center-learning-v1 stopped at5/6development
goals. No updates or results are appended to that failed study. The new TRAIN
rollouts passed the frozen data gate:846 source observations from6independent
resets,zero collisions/lanes,with one timeout preserved. They are not test data.

Before fitting,freeze two512unique-image manifests,left/right256each. Exactly
384teacher images are shared at the same slots. Control has128additional
teacher images;treatment replaces these with128learner-state RGB observations
(64/side,uniform temporal quotas across3episodes/side). Both start from the
same frozen5/6checkpoint,independent fresh Adam.0003,batch64,unchanged RGB CNN,
speed/command inputs,loss,desired teacher targets and preprocessing. Shared
slot permutation seed1009001,at most800updates/arm or180shared optimization
seconds,51200exposures/arm at the update bound. No augmentation/extra seed.
Learning uses no geometry;manifest truth is only for audits and subgroup metrics.

Source/hash checks exclude the old used96development frames and every native
frame from the already-used6condition paired screens. Development conditions
remain adaptive development,not an independent test. Preserve the original
pretraining-defined newTEST and all old holdouts. Screen both arms on the fixed
6development conditions;select treatment if6/6strict goals elsecontrol if6/6
else stop. Only a passing candidate can enter the previously fixed36reset
visual/simple-control comparison. Normal must remain6/6;eachside mean route
completion must exceed both simple controls by.20,and black/frozen/shuffle each
must have at most1/3goals per side. Only after that gate can the fixed72reset
newTEST run(12normal plus60controls),without test-led changes.

This replacement changes learner-state and target distributions. Continuous
frames are correlated and only3new independent episodes/side exist;it cannot
identify one unique geometric cause or establish unseen-road generalization.
Neither fitting nor teacher-labelled collection is driving success. Preserve
failed runs,all metrics,old9/9model and originals. All data/checkpoints/videos
stay local;no publishing,extra costs or system changes.

Executed paired fit:800updates and51200exposures/arm,33.190shared optimization
seconds,update bound reached. Control TRAIN steering MAE/max=.006695/.043761;
learner replacement=.011384/.162811;both wrong-sign0on their TRAIN pools.
Both real CNN gradient paths and weight changes were nonzero;checkpoint
roundtrip was exact and protected initialization unchanged. These are fitting
metrics,not a driving conclusion. Python134tests and Julia13focused assertions
passed. Evidence/manifests/weights remain in local
`../carla-ready-evidence/center-learning-v2/`;the old study is unchanged.

Both real six-condition screens passed6/6(left3/3,right3/3,zero lane/collision),
with818control and835replacement actions. There is no superiority result for
learner-state replacement. The predefined tie rule selected replacement weights
SHA256`00727d52ee032069dbddca0a395981e766776b732387dc08cfc8059fa87a2113`.
Actual-input replay deltas1.34110e-7/1.63913e-7;weights unchanged.

The separate36reset visual development stage passed once:normal3/3eachside;
black,frozen,shuffle,speed-only,fixed all0/3eachside. Normal mean route
completion left.964984/right.953023;simple controls at most.243202/.268628.
Thirty paired initial-state comparisons passed;36/36ready,1963actual controls,
1774online model calls,3871native captures. Input interventions were verified
in the actual network tensors;batch replay delta1.78814e-7. Black/right3timeouts
remain failures,no collision does not make them successes. No teacher main
queries/actions;native actors/container/settings/weather were released/restored.
This releases only the previously defined newTEST,not a generalization claim.

`export_ready_videos.py` exports every normal episode from already-audited
source+feedback RGB. Six screen clips total3169796bytes are only local;native
64x40sensor images are nearest-neighbor enlarged for viewing without added
detail. It verifies hashes,control-frame chain and decoded video frame count.
It does not execute a new run or imply wall-clock real-time driving.

```sh
python3 e2e/carla/center_dagger_learning.py --action freeze --output /new/empty/study --previous /path/center-learning-v1 --dagger /path/center-dagger-v1 --development /path/carla-scale-evidence/run-v1/development.csv
python3 e2e/carla/center_dagger_learning.py --action train --output /new/empty/study
```
