using Test
include("motion_lab.jl")
using .MotionLab

function displayed_position(table,t)
    # Reproduce the exported command-table convention without using the
    # underlying planner's at_time, phase lookup or interpolation routine.
    row = table[findlast(command->command[1]<=t,table)]
    start, position, velocity, acceleration, jerk = row
    h = t-start
    return position + velocity*h + acceleration*h*h/2 + jerk*h^3/6
end

@testset "Offline motion lab contract" begin
    data = MotionLab.examples()
    @test length(data.scenes) == 5
    @test length(data.radii) == 31 && length(data.periods) == 6
    @test all(diff(data.radii) .> 0) && all(diff(data.periods) .< 0)
    plans = [MotionLab.crossing(),
             [MotionLab.JuliaFunTraj.SyncResult([MotionLab.axis(-4.,2.,0.,0.,4.), MotionLab.axis(.75,0.,0.,0.,4.)],4.)],
             MotionLab.crossing(side=-1.), MotionLab.route(),
             [MotionLab.JuliaFunTraj.SyncResult([MotionLab.axis(3.,-4.,2.,0.,4.), MotionLab.axis(-2.,1.,0.,0.,4.)],4.)]]
    missed = detected = clear = 0
    for (scene_index,s) in enumerate(data.scenes)
        @test s.lower <= s.distance <= nextfloat(s.lower)
        @test all(table->issorted(first.(table)) && first(table)[1]==0 &&
                         last(table)[1]==s.duration,s.commands)
        @test s.segments[end] == s.duration
        for (i,rows) in enumerate(s.samples)
            @test rows[1][1]==0 && rows[end][1]==s.duration
            @test all(h->0 < h <= data.periods[i]+1e-14,diff(first.(rows)))
            @test all(rows) do row
                t,x,y,cx,cy,d = row
                px,py = (displayed_position(cmd,t) for cmd in s.commands)
                center = s.center + s.velocity*t + s.acceleration*t^2/2
                maximum(abs, (x-px,y-py,cx-center[1],cy-center[2],hypot(x-cx,y-cy)-d)) < 1e-12
            end
            windows = s.windows[i]
            @test length(windows) == length(rows)-1
            @test first(windows)[1] == 0 && last(windows)[2] == s.duration
            for (k,window) in enumerate(windows)
                start,stop,duration,v,a,j = window
                @test start == rows[k][1] && stop == rows[k+1][1]
                direct = MotionLab.JuliaFunTraj.motion_metrics(plans[scene_index]; t_start=start,t_stop=stop)
                @test [duration,v,a,j] == [direct.duration,direct.rms_velocity,direct.rms_acceleration,direct.rms_jerk]
            end
            for (index,r) in enumerate(data.radii)
                truth = s.contact[index] !== nothing
                info = s.coverage[index]
                span,phase = info.duration,info.phases[i]
                @test truth == !isempty(span.spans) == !isempty(phase.spans)
                @test 0 <= span.lower <= span.upper <= s.duration+1e-12
                @test 0 <= phase.lower <= phase.upper <= 1
                @test span.upper-span.lower < 1e-12 && phase.upper-phase.lower < 1e-12
                @test phase.lower*data.periods[i] <= span.upper+1e-12
                if index>1
                    @test s.coverage[index-1].phases[i].lower <= phase.upper
                end
                sampled = minimum(last,rows) <= r
                if sampled && !truth
                    error("a sampled contact is missing from the continuous answer")
                elseif sampled
                    detected+=1
                elseif truth
                    missed+=1
                else
                    clear+=1
                end
            end
        end
        scene_index==4 && @test (missed,detected,clear) == (69,345,330)
    end
    @test (missed,detected,clear) == (89,511,330)
    repeated = data.scenes[5].coverage[6]
    @test length(repeated.duration.spans)==2
    @test repeated.duration.lower <= sqrt(big(5))-sqrt(big(3)) <= repeated.duration.upper
    @test repeated.phases[2].lower <= 2-sqrt(big(3)) <= repeated.phases[2].upper
    @test data.scenes[2].coverage[16].duration.upper==0
    @test data.scenes[2].distance==.75
    @test data.scenes[4].contact[data.scenes[4].radius+1].segment==2
    mktempdir() do dir
        target = joinpath(dir,"report.html")
        @test MotionLab.export_lab(target,data) == target
        html = read(target,String)
        @test !occursin("__JULIAFUN_MOTION_DATA__",html)
        @test occursin(sprint(MotionLab.json,data),html)
        @test !occursin(r"<(?:script|link|img)[^>]*\s(?:src|href)=",html)
        @test_throws ErrorException MotionLab.export_lab(target,data)
        @test_throws ErrorException MotionLab.run([target])
        @test read(target,String) == html
        @test readdir(dir)==["report.html"]
    end
end
