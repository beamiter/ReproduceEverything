"""Export the three Unitree RL Gym MJCF scenes and their mesh dependencies."""
module UnitreeAssets

import UnitreeRLGym as U

const UPSTREAM = "https://github.com/unitreerobotics/unitree_rl_gym.git"

function export_scenes(source,dest)
    git = `git --no-replace-objects -C $source`
    readchomp(`$git rev-parse --verify HEAD`) == U.REVISION ||
        error("expected Unitree RL Gym at revision $(U.REVISION)")
    files = String[]
    function asset(path)
        # Read the pinned blob and compare the working copy byte for byte.
        # Parse only verified XML, even if the caller supplies a local clone.
        rel = replace(path,'\\'=>'/')
        src = joinpath(source,path)
        data = read(`$git cat-file blob $(U.REVISION * ":" * rel)`)
        isfile(src) && !islink(src) && read(src) == data ||
            error("missing or modified Unitree asset $rel")
        out = joinpath(dest,path)
        mkpath(dirname(out))
        write(out,data)
        push!(files,rel)
        return data
    end

    asset("LICENSE")
    for robot in U.ROBOTS
        path = relpath(U.scene_path(source,robot),source)
        dir = dirname(path)
        # The pinned MJCFs have one include per scene, one compiler meshdir
        # and explicit mesh files. Follow just these references.
        scene = String(asset(path))
        model = only(eachmatch(r"""<include\b[^>]*\bfile="([^"]+)"[^>]*>""",scene))[1]
        xml = replace(String(asset(joinpath(dir,model))),r"<!--.*?-->"s=>"")
        meshdir = only(eachmatch(r"""<compiler\b[^>]*\bmeshdir="([^"]+)"[^>]*>""",xml))[1]
        for m in eachmatch(r"""<mesh\b[^>]*\bfile="([^"]+)"[^>]*>""",xml)
            asset(joinpath(dir,meshdir,m[1]))
        end
    end
    # Catch staged changes even if the working copy was subsequently restored.
    success(`$git diff --cached --quiet HEAD -- $files`) || error("staged changes to Unitree assets")
    return length(files)
end

function main(args)
    1 <= length(args) <= 2 || error("usage: assets.jl NEW_DIR [LOCAL_UPSTREAM]")
    dest = abspath(args[1])
    (ispath(dest) || islink(dest)) && error("output path already exists: $dest")
    mkpath(dirname(dest))
    n = mktempdir(dirname(dest)) do tmp
        if length(args)==2
            source = abspath(args[2])
        else
            source = joinpath(tmp,"upstream")
            run(`git init --quiet $source`)
            run(`git -C $source fetch --quiet --depth=1 $UPSTREAM $(U.REVISION)`)
            run(`git -C $source checkout --quiet --detach FETCH_HEAD`)
        end
        stage = joinpath(tmp,"scenes")
        count = export_scenes(source,stage)
        mv(stage,dest)
        return count
    end
    println("Exported $n files from Unitree RL Gym $(U.REVISION) to $dest")
end

abspath(PROGRAM_FILE)==(@__FILE__) && main(ARGS)
end
