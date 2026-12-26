# Quick deployment check with the rounded web reset, without PHP5 or ONNX.
# For full-precision NPZ starts and perturbations use balance_eval.jl.
include("balance_eval.jl")

function demo_balance(file)
    model = endswith(lowercase(file),".json") ? load_gait(file) : deserialize(file)
    model isa Union{GaitPolicy,GaitLQRPolicy,RecoveryGait,LimitedGait} || error("expected a flat-ground gait")
    course = only(filter(c->c.name=="low_step__forward_walk0.8s_step0s",load_tables().courses))
    start = (;course.qpos,course.qvel,boxes=())
    p = Player(;policy=model)
    try
        stand = balance_trial!(p,start,:stand,1)
        walk = balance_trial!(p,start,:walk,1)
        println(JSON3.write((;stand,walk)))
        stand.passed && walk.passed || error("balance check failed")
    finally
        close(p)
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)<=1 || error("usage: demo_balance.jl [gait.json|trusted-gait-lqr.jls]")
    BLAS.set_num_threads(1)
    demo_balance(get(ARGS,1,joinpath(@__DIR__,"..","results","balance","gait.json")))
end
