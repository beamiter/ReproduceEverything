# Run from act/ with julia --project=. scripts/setup.jl [--reference | --physics-only] [--legacy]
import Downloads, SHA, ZipArchives
include(joinpath(@__DIR__, "..", "src", "assets.jl"))

const HF = "https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/resolve/"
const REVISION = Dict(:lerobot => "27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f",
                      :original => "57b06c959f625b9098b4a70f3d937ea47d594568")
const PYPI = "https://files.pythonhosted.org/packages/"
const MJ = PYPI * "27/45/f59df4d11130799bbded258ead963d7d58c93430b90ad93fc4b109e90179/" *
    "mujoco-3.3.7-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
const MJ237 = PYPI * "be/c8/183dee0066e64da88b50df6a72e96dc662ae1bc2c422a2d35605ff19e154/" *
    "mujoco-2.3.7-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
const GYM = PYPI * "2b/8a/1c6ce361b4a8c36458bb83efc528aa5f06e74ab2a311510c9f1d56e9aacc/" *
    "gym_aloha-0.1.5-py3-none-any.whl"

function fetch_asset(url, name, sha)
    path = joinpath(ASSETS, name)
    if !valid(path, sha)
        mktempdir(ASSETS) do dir
            tmp = joinpath(dir, name)
            println("Downloading ", name)
            retry(Downloads.download; delays=ExponentialBackOff(n=2))(url, tmp)
            valid(tmp, sha) || error("SHA-256 mismatch for $name")
            mv(tmp, path; force=true)
        end
    end
    println("Verified ", name)
    path
end

function extract(path, prefix, dest)
    zip = ZipArchives.ZipReader(read(path))
    for name in ZipArchives.zip_names(zip)
        startswith(name, prefix) && !endswith(name, "/") || continue
        parts = split(name[length(prefix)+1:end], '/')
        any(p -> p in ("..", ".", ""), parts) && error("Invalid archive entry")
        file = joinpath(dest, parts...)
        mkpath(dirname(file))
        write(file, ZipArchives.zip_readentry(zip, name))
    end
end

function build(legacy=false)
    Sys.islinux() && Sys.ARCH === :x86_64 || error("The pinned MuJoCo build requires Linux x86_64")
    mj = legacy ? fetch_asset(MJ237, "mj237.whl", "426af8965f8636d94a0f75740c3024a62b3e585020ee817ef5208ec844a1ad94") :
        fetch_asset(MJ, "mj.whl", "1afdf8880badccc6fdbef33e09967b6d8feeed3b951da881c4cc41addd1ecde9")
    gym = fetch_asset(GYM, "gym.whl", "1794dd9a1146268a9b56f4a4931bcba69ca27714c2ac9ac146e471801bf0c7b3")
    extract(gym, "gym_aloha/assets/", dirname(SCENE))
    extract(gym, "gym_aloha-0.1.5.dist-info/licenses/", joinpath(ASSETS, "gym-license"))
    if legacy
        dir = mkpath(joinpath(ASSETS, "mj237-license"))
        archive = ZipArchives.ZipReader(read(mj))
        for f in ("LICENSE", "LICENSES_THIRD_PARTY.md")
            write(joinpath(dir,f), ZipArchives.zip_readentry(archive,"mujoco-2.3.7.dist-info/"*f))
        end
    else
        extract(mj, "mujoco-3.3.7.dist-info/licenses/", joinpath(ASSETS, "mj-license"))
    end
    name = legacy ? "libmujoco.so.2.3.7" : "libmujoco.so.3.3.7"
    mktempdir(ASSETS) do dir
        # Never truncate a shared object that another Julia process has mapped.
        write(joinpath(dir, name), ZipArchives.zip_readentry(ZipArchives.ZipReader(read(mj)), "mujoco/"*name))
        mv(joinpath(dir, name), joinpath(ASSETS, name); force=true)
        extract(mj, "mujoco/include/", dir)
        src = joinpath(@__DIR__, "..", "src", "camera.c")
        tmp = joinpath(dir,"libaloha.so")
        rpath = "-Wl,-rpath,\$ORIGIN"
        run(`cc -O2 -fPIC -shared -Wl,-z,defs -I$dir $src -L$ASSETS -l:$name -l:libEGL.so.1 $rpath -o $tmp`)
        mv(tmp, legacy ? OLD_LIB : LIB; force=true)
    end
end

"--physics-only" in ARGS && "--reference" in ARGS &&
    error("--physics-only cannot be combined with --reference")
mkpath(ASSETS)
build()
"--legacy" in ARGS && build(true)
if !("--physics-only" in ARGS)
    for (key, rev) in REVISION
        fetch_asset(HF * rev * "/model.safetensors", "$key.safetensors", MODEL_SHA[key])
    end
    fetch_asset(HF * REVISION[:lerobot] * "/policy_preprocessor_step_3_normalizer_processor.safetensors",
                "stats.safetensors", STATS_SHA)
    if "--reference" in ARGS
        fetch_asset("https://raw.githubusercontent.com/huggingface/lerobot/" *
            "3c0a209f9fac4d2a57617e686a7f2a2309144ba2/lerobot/common/policies/act/modeling_act.py",
            "modeling_act.py", "10b35c63d56e51f917ae9c7c31b3f52e5f60b6e9bb97df3e80f683f12727932c")
    end
end
