# Prepared episode training data keeps actual controller history

The passed center v3 cohort starts main after teacher preparation. Its first
actual steering is nonzero,so the legacy `load_control_dataset` assumption of
zero prior steering incorrectly rejects a valid prepared episode.

Optional `episode_initial_steering` now explicitly declares one finite bounded
value per catalog episode. The reader uses it only to verify the first actuator
ledger link; subsequent links still come from prior actual commands. Legacy
datasets without this field retain the zero-reset contract. This controller
metadata never enters the RGB/speed/navigation policy inputs or desired target.
Missing/wrong/invalid declarations still fail. Five regression assertions cover
the warm start and legacy rejection behavior.

`center_dataset.py` creates a new compatible directory,never overwrites the
native collection. It derives initial steering from native ready-frame submission
logs,byte-verifies copiedRGB against source telemetry,keeps frames/labels/raw/
static/recommended/executed controls unchanged,and normalizes only the meaning
of requested columns to the pre-envelope raw teacher proposal if necessary.
Future producers directly record this schema and native initial history.

Actual v3 derivation:810samples,0requested value cells needed normalization
(raw and limited teacher outputs happened to coincide in this cohort);allRGB,
targets and actual controls unchanged. Initial steering values are
[-.156986,.167299,-.113008,.211751,.254893,-.069316]. Original sourceCSV remains
immutable;derivedCSVline endings and metadata differ. The updated real Julia
reader successfully loaded all810images with desired supervision after
validating the control chains. Separate native sourceRGB/Float32hash/speed/
source-to-next-frame audit passed with speed error0. No training has occurred
as part of this conversion. The original failed teacher cohorts remain excluded
from learning;future learning uses only independently frozen TRAIN manifests.
