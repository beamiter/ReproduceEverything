# Export only the simulation and mocap inputs. Native inference needs none of these.
const REV = "efd76761bf77f864c73b54a09486c882d87638d5"
const INPUTS = ["LICENSE","NOTICE","THIRD_PARTY_LICENSES",
    "src/holosoma/holosoma/data/robots/g1","src/holosoma/holosoma/data/robots/t1",
    "src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.xml",
    "src/holosoma_retargeting/holosoma_retargeting/models/g1/assets",
    "src/holosoma_retargeting/holosoma_retargeting/demo_data/climb/mocap_climb_seq_0"]
function export_assets(out,checkout)
    ispath(out) && error("choose a new directory")
    mkpath(dirname(out))
    mktempdir(dirname(out)) do dir
        if isnothing(checkout)
            checkout = joinpath(dir,"source")
            run(`git init --quiet $checkout`)
            run(`git -C $checkout fetch --depth=1 https://github.com/amazon-far/holosoma.git $REV`)
        end
        dest = mkdir(joinpath(dir,"assets"))
        run(pipeline(`git -C $checkout archive $REV -- $INPUTS`,`tar -x -C $dest`))
        write(joinpath(dest,"REVISION"),REV*"\n")
        mv(dest,out)
    end
    println(out)
end
1 <= length(ARGS) <= 2 || error("assets.jl OUTPUT [EXISTING_GIT_CHECKOUT]")
export_assets(abspath(ARGS[1]),length(ARGS)==2 ? abspath(ARGS[2]) : nothing)
