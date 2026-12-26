using Holosoma, JSON3, LinearAlgebra
BLAS.set_num_threads(1)
1 <= length(ARGS) <= 2 || error("export_motion.jl FIT_DIR [FPS_AFTER_DECIMATION]")
dir = ARGS[1]
summary = JSON3.read(read(joinpath(dir,"retarget.json")))
q = reshape(reinterpret(Float64,read(joinpath(dir,"qpos.f64"))),36,:)
summary.frames == size(q,2) || error("wrong pose count")
fps = length(ARGS)==2 ? parse(Float64,ARGS[2]) : 30.
println(JSON3.write(export_motion(q,joinpath(dir,"climb_g1.npz");fps)))
