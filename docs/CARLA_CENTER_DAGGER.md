# Independent TRAIN learner-state correction collection

The completed matched center study achieved actual fresh5/6development goals
(right3/3,left2/3),control0/6,with all initial footprints ready. It did not meet
6/6,so that study stops with no visual/newtest release and no extra updates.
The remaining left error accumulates late in the curve. A new bounded study
tests learner-state supervision,not more color/normalization/hyperparameter search.

Freeze6independent TRAIN resets using only the existing teacherTRAIN initial
conditions(-.10,0,+.10lateral,zero yaw,nominal3.5,bounded landing). They differ
from the usedDEV and predefined newTEST;noDEV frames/control sequences copied.
New identities1008101–1008106/order1008000. The frozen5/6fresh checkpoint
generates main actions from actual RGB/speed/catalogcommand2 only. Teacher
queries provide current raw/static/rate-limited labels,never control or model
inputs. No teacher correction after preparation;both actual learner request and
bounded native submission are saved separately. Inference/evaluation transport
still forbids teacher labels;this separate transport explicitly requires TRAIN.

<=32prep+200main/reset,<=1200online model calls,<=1560native captures;
readiness/full-footprint and strict terminal rules unchanged. Keep failures;
learner goals are not a data-quality requirement or independent validation.
Need all6ready,>=24source observations each,zero collisions,>=64unique images
eachside plus native frame/label/action/input and exact-context model replay.
Otherwise stop,no extrareset. Source label precedes learner physics advancement,
static desired is supervised independently of actuator history. Declared warm
initial steering is checked by the real Julia loader;no cached control labels.

Only if valid,next separately freeze two512unique-image training arms with
384shared teacher images:control128moreteacher vs treatment128learner states
(64eachside),same original512total,left/right256,matching initial5/6weights,
slot order,batch64,Adam/loss/preprocessing,<=800updates/180sharedseconds.
No training in this collection. UsedDEV stays development;predefined unobserved
newTEST remains fixed and is never touched before full development gates.

ExistingCARLA/Epic/task-owned loopback,whole-task evidence+runtime+logreserve
<=2GiB,free>=15GiB;resource snapshots distinguish active runtime/globalGPU
state from post-runtime baseline. No paid resources,global dependency changes,
push/upload,realvehicle deployment or replacement of the9/9successful model.

Executed locally: six resets all ready after25 preparation ticks;846 learner
actions/online forwards,1164 native captures. Left516 and right330 unique RGB
observations;no collision or lane event. Five TRAIN runs reached strict goals;
the other left run timed out after200 steps with CTE+.325m and is retained.
These are generator rollouts for supervision,not independent validation.
The actual Julia TRAIN reader and batch replay passed all846 input hashes;
maximum online/offline difference1.78814e-7,model parameters unchanged.
Additional native checks cover consecutive frames,weather,mount,actor identity
and camera/physics attributes. The container and actors were released.
Whole-task evidence+runtime peak471129165bytes;free201532538880bytes.
Python132tests passed;Julia collector preflight passed. No training or test.

Reproduce collection with new empty output (requires the documented local
checkpoints and native CARLA installation):

```sh
python3 e2e/carla/center_dagger_experiment.py --action freeze --output /new/empty/run --teacher /path/center-train-v3 --study /path/center-learning-v1 --client /path/carla-client
JULIA_DEPOT_PATH=/tmp/juliafun-depot:$HOME/.julia python3 e2e/carla/center_dagger_experiment.py --action run --output /new/empty/run
```

Local evidence: `../carla-ready-evidence/center-dagger-v1/` with frozen
contract/source,original BGRA/RGB,teacher and learner ledgers,native-analysis,
native-extra-certificate,replay/proof.toml,outcome and cleanup. Never upload
these raw observations or diagnostic weights automatically.
