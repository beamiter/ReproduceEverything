const ASSETS = normpath(joinpath(@__DIR__, "..", "assets"))
const MODEL_SHA = Dict(
    :lerobot => "6fe4fbeb8d5f9c5bf4a865c2d2385f67364816b197683757e580bc66a52aa7a2",
    :original => "1a52e8483fd35977dfc0d3dffd17acf2426d0e612ec2a1f65a2d5a72f92be789")
const STATS_SHA = "d1cf555d55ae82eb483cbfb8ca9cd93c9810f8c923aed65028e6593a12a9ac3c"
const LIB = joinpath(ASSETS, "libaloha.so")
const SCENE = joinpath(ASSETS, "scene", "bimanual_viperx_transfer_cube.xml")
valid(path, hash) = isfile(path) && bytes2hex(open(SHA.sha256, path)) == hash
const OLD_LIB = joinpath(ASSETS, "libaloha_237.so")
# A single backend per process. Choose before resolving any MuJoCo symbols.
const active_lib = Ref(LIB)
function __init__()
    version = get(ENV, "ACT_MUJOCO","3.3.7")
    version in ("3.3.7", "2.3.7") || error("ACT_MUJOCO must be 2.3.7 or 3.3.7")
    active_lib[] = version == "2.3.7" ? OLD_LIB : LIB
end
library() = active_lib[]
