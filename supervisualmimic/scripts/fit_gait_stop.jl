# julia --project=. scripts/fit_gait_stop.jl runs/balance/robust-25.jls runs/lqr.jls
# Fit from a trusted local GaitPolicy checkpoint and one PHP5 training reset.
using SuperVisualMimic, Serialization, LinearAlgebra, JSON3, SHA

function fit_gait_stop(input,output;landing_seed=81)
    ispath(output) && error("choose a new output filename")
    endswith(lowercase(output),".json") && error("output is a Julia checkpoint, use a .jls filename")
    base = endswith(lowercase(input),".json") ? load_gait(input) : deserialize(input)
    base isa GaitPolicy || throw(ArgumentError("expected a GaitPolicy checkpoint"))
    dir = joinpath(SuperVisualMimic.asset_root(),"php_g1_npz_split","train")
    path = first(filter(p->startswith(basename(p),"low_step__forward") && endswith(p,".npz"),
                        readdir(dir;join=true)))
    s = Simulator()
    try
        clip = load_clip(path,s.meta;variant=0)
        policy = fit_gait_lqr(s,base,clip;landing_seed)
        mkpath(dirname(abspath(output)))
        SuperVisualMimic._atomic_serialize(output,policy)
        println(JSON3.write((;clip=clip.name,variant=0,landing_seed,base_sha256=bytes2hex(open(sha256,input)),
            policy_sha256=bytes2hex(open(sha256,output)),bytes=filesize(output),
            period=policy.period,walk=policy.walk,braking=size(policy.targets,2)-policy.walk)))
        policy
    finally
        close(s)
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==2 || error("usage: fit_gait_stop.jl gait.json|trusted-gait.jls new-policy.jls")
    BLAS.set_num_threads(1)
    fit_gait_stop(ARGS...)
end
