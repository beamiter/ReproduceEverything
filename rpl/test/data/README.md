# Independent inference references

The files contain regression data, without model weights. The reference computations used CPU,
one thread, ONNX Runtime 1.32.0 and PyTorch 2.16.0+cpu. The Julia verifier uses neither runtime.

* `reference.json` contains 12 examples per released checkpoint. The deterministic input
  generators, seeds and alternate upper-body history are in `scripts/verify.jl`. The first
  example is all zero. The velocity sweep covers both directions and the gates. For the two
  students, each row was passed to its released ONNX graph as a separate batch of one. For the
  four teacher routes, the actor and critic state dictionaries from the corresponding PyTorch
  files were loaded into independent CPU networks. The lower branch applies two 4×4 convolutions
  (stride 2, padding 1, 16 channels, intervening ReLU) to the 16×10 scan and prepends those
  features to the state. Both branches use ELU hidden layers of widths 512, 256, 256 and 128.
  The two actor outputs concatenate to 29 actions. The two critics return one value each.
* `sim2sim.zip` contains `holosoma.f32` and `original.f32`, each 400 rows of 5,790 little-endian
  Float32 values in row-major order. Per row, the first 575 entries are the five proprioception
  frames collected by the controller, followed by 5,184 depth values and 2 velocity commands.
  These 5,761 values are the lower ONNX input and the first 575 also form the upper input.
  The last 29 values are **ONNX Runtime predictions** on exactly those two inputs. No Julia
  prediction is used as its own target. Row groups of 100 correspond to stand, forward,
  backward, platform in `scripts/evaluate.jl`. The data preserve consecutive observations
  to avoid depending on identical contact dynamics on another computer. Each Julia call in
  `scripts/verify.jl` replays one row. To collect new inputs, pass an `onstep(name,task,s,o,x)`
  callback to `RPLEvaluation.evaluate` and read `RPL.student_inputs(o.obs)`.

All reference comparisons fail on an unexpected shape, nonfinite difference or maximum absolute
error of at least 0.00005. The release hashes and measurements are in `results/verification.json`.
