# Provenance and inherited license review

The provider was moved from `beamiter/jwm` commit
`b30f3804926d912cd62dafc8da5eb20de9607416`, preserving its original source and
the JWM [MIT notice](LICENSE). This move does not relicense upstream code.

* WaterLily.jl is a dependency (not vendored). Its upstream
  [MIT license](https://github.com/WaterLily-jl/WaterLily.jl/blob/master/LICENSE.md)
  is reproduced in `LICENSES/WaterLily-MIT.md`.
* `hover.jl` explicitly describes an independently authored public-API adapter,
  with no implementation copied from WaterLily-Examples.
* Existing `src/cases/jelly.jl` explicitly describes an adaptation of upstream
  `examples/ThreeD_Jelly.jl`, and retains its A/B/C motion-map structure. The
  [WaterLily-Examples license](https://github.com/WaterLily-jl/WaterLily-Examples/blob/main/LICENSE)
  is GPL version 3; its full text is preserved in
  `LICENSES/WaterLily-Examples-GPL-3.0.txt`. The inspected upstream example has
  blob SHA `0900ee1481831248e06775b6797db8abeaabc04f`.

The inherited repository-wide MIT declaration does not establish the provenance
or licensing compatibility of this particular adaptation. Its provenance and
any redistribution obligations need maintainer review before publication. No
claim that the entire moved tree is independently authored or uniformly MIT
is made here. Original attribution is retained rather than silently removed.

All other optional Julia packages remain ordinary package-manager dependencies;
their licenses are not changed by this extraction. No upstream examples or
third-party runtime code were newly copied into the SDK or compositor bridge.
