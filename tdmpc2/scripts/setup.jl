import Downloads, SHA, ZipArchives
include(joinpath(@__DIR__,"..","src","assets.jl"))

function fetch(url,filename,digest)
    file = joinpath(ASSETS,filename)
    if !valid(file,digest)
        mktempdir(ASSETS) do dir
            tmp = joinpath(dir,filename)
            println("Downloading ",filename)
            retry(Downloads.download;delays=ExponentialBackOff(n=2))(url,tmp)
            valid(tmp,digest) || error("Digest mismatch for $filename")
            mv(tmp,file;force=true)
        end
    end
    println("Verified ",filename)
    file
end

function prepare()
    Sys.islinux() && Sys.ARCH===:x86_64 || error("Bundled MuJoCo requires Linux x86_64")
    site = "https://files.pythonhosted.org/packages/"
    path = fetch(site*"27/45/f59df4d11130799bbded258ead963d7d58c93430b90ad93fc4b109e90179/"*
                 "mujoco-3.3.7-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
                 "mj.whl","1afdf8880badccc6fdbef33e09967b6d8feeed3b951da881c4cc41addd1ecde9")
    wheel = fetch(site*"3c/21/bb76f83c0489a2fa2f4bac911e5ccaf66aac029e10b173aab70e3bf7379f/"*
                  "dm_control-1.0.34-py3-none-any.whl",
                  "dmc.whl","0ecb93d28c43f7dd1b20182df2bcd3caea413d6e945669470649b49fc13cc1c5")
    mj,dmc = ZipArchives.ZipReader(read(path)),ZipArchives.ZipReader(read(wheel))
    function extract(z,prefix,dir)
        for name in ZipArchives.zip_names(z)
            startswith(name,prefix) && !endswith(name,"/") || continue
            parts = split(name[length(prefix)+1:end],'/')
            any(x->x in ("..",".",""),parts) && error("Unsafe path")
            file = joinpath(dir,parts...)
            mkpath(dirname(file))
            write(file,ZipArchives.zip_readentry(z,name))
        end
    end
    scene = mkpath(joinpath(ASSETS,"suite"))
    for name in ("walker","cheetah","pendulum","reacher","acrobot","cartpole",
                 "common/visual","common/skybox","common/materials")
        mkpath(dirname(joinpath(scene,name)))
        write(joinpath(scene,name*".xml"),ZipArchives.zip_readentry(dmc,"dm_control/suite/$name.xml"))
    end
    extract(mj,"mujoco-3.3.7.dist-info/licenses/",joinpath(ASSETS,"mj-license"))
    extract(dmc,"dm_control-1.0.34.dist-info/licenses/",joinpath(ASSETS,"dm-license"))
    mktempdir(ASSETS) do dir
        lib = "libmujoco.so.3.3.7"
        write(joinpath(dir,lib),ZipArchives.zip_readentry(mj,"mujoco/"*lib))
        mv(joinpath(dir,lib),joinpath(ASSETS,lib);force=true)
        extract(mj,"mujoco/include/",dir)
        code = joinpath(@__DIR__,"..","src","bridge.c")
        out = joinpath(dir,"libdmc.so")
        rpath = "-Wl,-rpath,\$ORIGIN"
        run(`cc -O2 -shared -fPIC -Wl,-z,defs -I$dir $code -L$ASSETS -l:$lib $rpath -o $out`)
        mv(out,LIB;force=true)
    end
end

mkpath(ASSETS)
if "--sim-only" in ARGS && length(ARGS)!=1
    error("--sim-only installs just the simulator and cannot be combined with other flags")
end
models = "--sim-only" in ARGS ? Symbol[] : [:mt30,:mt80]
if "--single" in ARGS
    append!(models,Symbol.(TASKS))
end
for arg in ARGS
    startswith(arg,"--task=") || continue
    task = split(arg,'=';limit=2)[end]
    task in TASKS || error("Unknown task $task")
    push!(models,Symbol(task))
end
for key in unique(models)
    folder = key in (:mt30,:mt80) ? "multitask" : "dmcontrol"
    name = modelname(key)
    fetch("https://huggingface.co/nicklashansen/tdmpc2/resolve/$REV/$folder/$name",name,SHA_MODEL[key])
end
"--models-only" in ARGS || prepare()
