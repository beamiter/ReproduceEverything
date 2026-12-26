# julia --project=. scripts/setup.jl [--demos] [--physics-only]
import Downloads, SHA, ZipArchives
include(joinpath(@__DIR__, "..", "src", "assets.jl"))

const DATA = "https://diffusion-policy.cs.columbia.edu/data/"
const CKPT = DATA * "experiments/low_dim/pusht/diffusion_policy_transformer/" *
    "train_0/checkpoints/epoch%3D0850-test_mean_score%3D0.967.ckpt"
const PYMUNK = "https://files.pythonhosted.org/packages/d2/35/" *
    "e22b68e0745e78a883667153ca78c0338d4c7b74b489efad5d25e79fcfc6/pymunk-6.2.1.zip"
const PM_SHA = "18ae0f83ec2dc20892b98c84127ce9149ab40fa3c3120097377e1506884b27b8"

function fetch_verified(url, file, sha)
    if !(isfile(file) && bytes2hex(open(SHA.sha256, file)) == sha)
        mktempdir(ASSETS) do dir
            out = joinpath(dir, "fetch.zip")
            println("Downloading ", basename(file))
            retry(Downloads.download; delays=ExponentialBackOff(n=2))(url, out)
            bytes2hex(open(SHA.sha256, out)) == sha || error("SHA-256 mismatch for $url")
            mv(out, file; force=true)
        end
    end
    println("Verified ", basename(file))
end

function build_chipmunk()
    file = joinpath(ASSETS, "pymunk.zip")
    fetch_verified(PYMUNK, file, PM_SHA)
    zip = verified_zip(file, PM_SHA)
    prefix = "pymunk-6.2.1/Chipmunk2D/"
    mktempdir(ASSETS) do dir
        for name in ZipArchives.zip_names(zip)
            startswith(name, prefix) && !endswith(name, "/") || continue
            path = joinpath(dir, name[length(prefix)+1:end])
            mkpath(dirname(path))
            write(path, ZipArchives.zip_readentry(zip, name))
        end
        cc = get(ENV, "CC", "cc")
        sources = sort(filter(f -> endswith(f, ".c"), readdir(joinpath(dir, "src"); join=true)))
        inc, lib = joinpath(dir, "include"), joinpath(dir, basename(LIB))
        run(`$cc -O3 -DNDEBUG -std=gnu99 -fPIC -shared -ffp-contract=off -I$inc $sources -lm -pthread -o $lib`)
        cp(joinpath(dir, "LICENSE.txt"), joinpath(ASSETS, "Chipmunk-LICENSE.txt"); force=true)
        write(joinpath(ASSETS, "Pymunk-LICENSE.txt"), ZipArchives.zip_readentry(zip, "pymunk-6.2.1/LICENSE.txt"))
        mv(lib, LIB; force=true)
    end
    println("Built ", LIB)
end

all(arg -> arg in ("--demos", "--physics-only"), ARGS) || error("Unknown option")
mkpath(ASSETS)
"--physics-only" in ARGS || fetch_verified(CKPT, CHECKPOINT, CHECKPOINT_SHA)
"--demos" in ARGS && fetch_verified(DATA * "training/pusht.zip", DEMOS, DEMO_SHA)
build_chipmunk()
