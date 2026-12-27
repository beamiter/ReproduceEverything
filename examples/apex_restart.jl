# julia -O0 --startup-file=no --project=rl examples/apex_restart.jl
function run_apex_restart()
    project = normpath(joinpath(@__DIR__, "..", "rl"))
    test = joinpath(@__DIR__, "test_apex_restart.jl")
    julia = `$(Base.julia_cmd()) --startup-file=no --project=$project`
    # No Julia objects survive from one test process to the next. Only the
    # files created in this private directory cross the session boundary.
    mktempdir() do dir
        run(`$julia $test save $dir`)
        run(`$julia $test load $dir`)
    end
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    isempty(ARGS) || error("usage: apex_restart.jl")
    run_apex_restart()
end
