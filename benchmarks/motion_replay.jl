# Replay the motion lab's acceleration commands with the adaptive flow solver.
# No display, plotting package, exported HTML or network access is required.
module MotionReplay

include(joinpath(@__DIR__, "..", "examples", "motion_lab.jl"))
include(joinpath(@__DIR__, "..", "diffusion", "diffusion_final.jl"))
using .JuliaFunDiffusion: adaptive_integrate_field

# Integrate position, velocity and the two squared-signal integrals on each
# axis. Only the initial state and the acceleration schedule are inputs.
# Acceleration is continuous even where its slope (jerk) jumps.
function replay(scene, grid, stops)
    commands = scene.commands
    starts = [first.(axis) for axis in commands]
    x0 = zeros(4, length(commands))
    for (col, axis) in enumerate(commands)
        x0[1:2,col] = (grid[1] == 0 ? first(axis) : last(axis))[2:3]
    end
    function field!(dy,y,t)
        for col in axes(y,2)
            row = commands[col][searchsortedlast(starts[col], t[col])]
            a = row[4] + (t[col]-row[1])*row[5]
            v = y[2,col]
            dy[1,col] = v
            dy[2,col] = a
            dy[3,col] = v*v
            dy[4,col] = a*a
        end
    end
    return adaptive_integrate_field(field!, x0; inplace=true,
        tspan=(first(grid),last(grid)), saveat=grid, tstops=stops, rtol=1e-10, atol=1e-12)
end

function errors(scene, times, states)
    position = velocity2 = acceleration2 = 0.
    indices = Dict(t => i for (i,t) in enumerate(times))
    for rows in scene.samples, row in rows
        i = indices[row[1]]
        position = max(position, hypot(states[1,1,i]-row[2], states[1,2,i]-row[3]))
    end
    for windows in scene.windows, window in windows
        lo, hi, dt, v, a, _ = window
        i, j = indices[lo], indices[hi]
        # Reverse integration gives negative accumulated values. Taking
        # the difference in increasing physical time works in both cases.
        integral(k) = sum(states[k,c,j]-states[k,c,i] for c in axes(states,2))
        velocity2 = max(velocity2, abs(integral(3)-dt*v^2))
        acceleration2 = max(acceleration2, abs(integral(4)-dt*a^2))
    end
    return (;position, velocity2, acceleration2)
end

function run()
    data = MotionLab.examples()
    n = 0
    for scene in data.scenes
        times = sort!(unique([r[1] for rows in scene.samples for r in rows]))
        knots = sort!(unique([r[1] for axis in scene.commands for r in axis]))
        n += sum(length, scene.windows)
        for backward in (false,true)
            grid = backward ? reverse(times) : times
            stops = backward ? reverse(knots) : knots
            sol = replay(scene, grid, stops)
            @assert sol.times == grid && sol.time == last(grid)
            @assert sol.evaluations == 1+6*(sol.accepted+sol.rejected)
            err = errors(scene, sol.times, sol.saved)
            @assert maximum(err) < 1e-7
            println(scene.name, backward ? " reverse" : " forward", " calls=",sol.evaluations,
                    " breaks=",length(knots)-2," errors=",err)
            if length(knots) > 2
                free = replay(scene, grid, ())
                println("  without stops calls=", free.evaluations,
                        " errors=", errors(scene, free.times, free.saved))
            end
        end
    end
    println("Checked ",n," windows in both directions across ",length(data.scenes)," scenes")
end

end
abspath(PROGRAM_FILE) == (@__FILE__) && MotionReplay.run()
