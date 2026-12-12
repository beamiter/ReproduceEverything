# Standard-library-only TOPICO -> sampled ankle -> motor analysis.
include(joinpath(@__DIR__, "..", "src", "PlannedAnkle.jl"))
using .PlannedAnkle

waypoints=[0.12 -0.08 0.0; 0.06 -0.05 0.0]
result=plan_ankle_trajectory([0.,0.],waypoints;dt=0.02,
                            ankle_options=(max_motor_step=0.1,))
@assert result.success && all(result.frame_valid)
@assert maximum(abs,result.ankle.rod_errors) < 1e-12
@assert isapprox(result.positions[:,end],waypoints[:,end];atol=1e-8)
println("Planned segments ",length(result.segments))
println("Valid sampled frames ",count(result.frame_valid),"/",length(result.times))
println("Duration ",result.times[end]," s")
println("Peak sampled ankle speed ",maximum(abs,result.velocities)," rad/s")
println("Peak sampled motor speed ",maximum(abs,result.ankle.motor_velocities)," rad/s")
println("Peak sampled motor acceleration ",maximum(abs,result.ankle.motor_accelerations)," rad/s²")
println("Closest stop ",result.mechanical.worst)

# A reversal can cross a stop between two otherwise legal phase boundaries.
reversal=plan_ankle_trajectory([0.,0.221],reshape([0.,0.221],2,1);
    initial_velocity=[0.,0.2],waypoint_velocities=reshape([0.,-0.2],2,1),dt=1.)
@assert all(reversal.frame_valid) && !reversal.success
@assert reversal.status==:mechanical_violation
println("Inter-sample stop violation ",reversal.mechanical.worst)

# Joint-space planning can succeed while the ankle geometry cannot close.
# Preserve this failure as evidence instead of claiming a successful plan.
invalid=plan_ankle_trajectory([0.,0.],reshape([1.,0.],2,1);dt=0.05)
@assert !invalid.success && invalid.status==:ankle_invalid
@assert any(!,invalid.frame_valid)
println("Failure witness ",invalid.status," at frame ",invalid.failure.frame,
        " with ",invalid.ankle.diagnostics[invalid.failure.frame].status)
