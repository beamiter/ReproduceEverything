using BimanualACT
include("traces.jl")
function verify_handoff(dir)
    zip = ZipArchives.ZipReader(read(joinpath(dir,"trajectories.zip")))
    rows = json(joinpath(dir,"evaluation.json"))
    @assert length(rows) == length(ZipArchives.zip_names(zip)) > 0
    @assert allunique(r.seed for r in rows)
    World() do env
        for row in rows
            mat = read_track(zip,"scratch",row)
            @assert row.steps==300
            reset!(env,row.seed)
            @assert Float32.(pose(env))==mat[1:23,1]
            first_hit = held = 0
            for t in 1:300
                r = step!(env,view(mat,24:37,t+1))
                @assert r == mat[38,t+1] && Float32.(pose(env))==mat[1:23,t+1]
                first_hit==0 && r==4 && (first_hit=t)
                held = left_holds(env) ? held+1 : 0
            end
            @assert first_hit==row.first_success
            @assert held==row.hold_steps && (held>=10)==row.left_hold
        end
    end
    (;n=length(rows),success=count(r->r.success,rows),left_hold=count(r->r.left_hold,rows),
      steps=sum(r.steps for r in rows))
end
if abspath(PROGRAM_FILE)==@__FILE__
    println(verify_handoff(isempty(ARGS) ? joinpath(RESULTS,"handoff") : only(ARGS)))
end
