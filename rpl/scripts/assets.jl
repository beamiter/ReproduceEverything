"""Fetch pinned upstream data only. Git 2.25+ is required. Never overwrite a checkout."""
module RPLAssets
using RPL
const SOURCE = "1ca0250ba3745381cfbfb2b72ebcf55e995076da"
const HOLOSOMA = "91647eed1ba82db3b242cd1057035ab76b63c5c0"

function fetch_tree(output,repo,revision,paths)
    mktempdir() do scratch
        run(`git -C $scratch init -q`)
        run(`git -C $scratch remote add origin https://github.com/amazon-far/$repo.git`)
        run(`git -C $scratch fetch --depth=1 --filter=blob:none origin $revision`)
        readchomp(`git -C $scratch rev-parse FETCH_HEAD`) == revision || error("unexpected revision")
        run(`git -C $scratch restore --source=FETCH_HEAD --worktree -- $paths`)
        for path in paths
            dest = joinpath(output,path)
            mkpath(dirname(dest))
            cp(joinpath(scratch,path),dest)
        end
    end
end
function prepare(output;models_only=false)
    (ispath(output) || islink(output)) && error("expected a new assets directory")
    parent = dirname(abspath(output))
    mkpath(parent)
    mktempdir(parent) do temp
        dir = mkdir(joinpath(temp,"assets"))
        paths = ["LICENSE","NOTICE","rpl_training/data/models","rpl_sim2sim/models"]
        models_only || append!(paths,["rpl_sim2sim/assets","rpl_training/data/motions"])
        fetch_tree(dir,"RPL",SOURCE,paths)
        if !models_only
            fetch_tree(joinpath(dir,"thirdparty","holosoma"),"holosoma",HOLOSOMA,
                       ["LICENSE","src/holosoma/holosoma/data/robots/g1/meshes"])
        end
        files = RPL.checkpoint_paths(dir)
        RPL.load_student(files.holosoma)
        RPL.load_student(files.original)
        RPL.load_teachers(dir)
        mv(dir,output)
    end
    println("Verified two students and four teacher routes in ",output)
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    length(ARGS)==1 || (length(ARGS)==2 && ARGS[2]=="--models-only") ||
        error("usage: assets.jl NEW_DIRECTORY [--models-only]")
    prepare(ARGS[1];models_only=length(ARGS)==2)
end
end
