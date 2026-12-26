const ASSETS = normpath(joinpath(@__DIR__,"..","assets"))
const LIB = joinpath(ASSETS,"libdmc.so")
const REV = "8fb2a82efb3bae96941da440128fe1332e4394fd"
# First twelve rows in the official MT30 and MT80 tables, indexed from one in Julia.
const TASKS = ("walker-stand","walker-walk","walker-run","cheetah-run",
               "reacher-easy","reacher-hard","acrobot-swingup","pendulum-swingup",
               "cartpole-balance","cartpole-balance-sparse","cartpole-swingup",
               "cartpole-swingup-sparse")
modelname(key) = key in (:mt30,:mt80) ? "$key-1M.pt" : "$key-1.pt"
valid(file,digest) = isfile(file) && bytes2hex(open(SHA.sha256,file))==digest

const CHECKPOINTS = joinpath(@__DIR__,"..","checkpoints.sha256")
Base.include_dependency(CHECKPOINTS)
const SHA_MODEL = let
    hashes = Dict(name=>digest for (digest,name) in split.(readlines(CHECKPOINTS)))
    Dict(k=>hashes[modelname(k)] for k in (:mt30,:mt80,Symbol.(TASKS)...))
end
