using Holosoma, LinearAlgebra, JSON3
BLAS.set_num_threads(1)
length(ARGS)==1 || error("retarget.jl NEW_OUTPUT_DIR")
dir = mkdir(ARGS[1])
s = Simulator(load_policy(:g1_ppo))
try
    result = retarget(s,load_climb())
    q = result.poses
    summary = (source=Holosoma.CLIMB_SHA,frames=size(q,2),markers=14,
               scale=1.32/1.78,iterations=6,home_mpjpe=result.home_mpjpe,mpjpe=result.mpjpe,
               joint_violations=count(q[8:end,:] .< Holosoma.G1_LO)+count(q[8:end,:] .> Holosoma.G1_HI))
    println(JSON3.write(summary))
    write(joinpath(dir,"retarget.json"),JSON3.write(summary)*"\n")
    write(joinpath(dir,"qpos.f64"),q)
finally
    close(s)
end
