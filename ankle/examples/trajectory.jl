# Run from any working directory with Julia's standard library only.
include(joinpath(@__DIR__, "..", "src", "ParallelAnkle.jl"))
using .ParallelAnkle

g=g1_geometry()
times=collect(0.0:0.02:1.0)
angles=hcat(([0.12sin(2t),0.08cos(3t)] for t in times)...)
velocities=hcat(([0.24cos(2t),-0.24sin(3t)] for t in times)...)
accelerations=hcat(([-0.48sin(2t),-0.72cos(3t)] for t in times)...)
result=analyze_trajectory(g,times,angles;ankle_velocities=velocities,
                          ankle_accelerations=accelerations,max_motor_step=0.1)
@assert all(result.valid)
@assert maximum(abs,result.rod_errors) < 1e-12
println("Valid samples ",count(result.valid),"/",length(times))
println("Peak sampled motor speed ",maximum(abs,result.motor_velocities)," rad/s")
println("Peak sampled motor acceleration ",maximum(abs,result.motor_accelerations)," rad/s²")

# A geometric failure interrupts seed continuation. The following frame uses
# the original seed and explicitly records :restart.
broken=analyze_trajectory(g,[0.,0.5,1.],[0. 1. 0.;0. 0. 0.])
@assert [d.status for d in broken.diagnostics]==[:ok,:unreachable,:ok]
@assert broken.diagnostics[3].seed_source==:restart
println("Failure example ",[d.status for d in broken.diagnostics])
println("Seed sources ",[d.seed_source for d in broken.diagnostics])
