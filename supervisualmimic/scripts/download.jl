# julia --project=supervisualmimic supervisualmimic/scripts/download.jl [php5] [parkour16]
# SVM_ROOT selects the destination. SVM_ASSET_MIRROR is an optional local
# directory of the original files (name the pinned wheel mujoco.whl).
using CodecZlib: GzipDecompressorStream
import Downloads, SHA, Tar, ZipArchives

const WEB = "https://raw.githubusercontent.com/SuperVisualMimic/supervisualmimic.github.io/" *
            "6097b0c1c79d595d81f4466935e57253b1bb2411/web_demo/assets/"
const WHEEL = "https://files.pythonhosted.org/packages/d1/8d/" *
              "02517dee6ae29fa22c4c739a07c6f295db9faa2a23028f9e48b28c2f697f/" *
              "mujoco-3.16.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
const CLIPS = Dict(
    "php5" => (folder="php_g1_npz_split", id="19YmOzCZQ6fQh0ur6YJIdO3pzswO4Sc2Y",
        archive="1290bfd348ee44b45583a41389081f2e6526b3299ee09771e511a8efddc59b14",
        tree="ef3cb089687f92d53fdab22292545b6666e1a693aa06e05868ed3f02180b3b1e"),
    "parkour16" => (folder="php_stage6_split", id="1DFBm5taXcQyBn6R5_Ge33l2pRFoOOAGX",
        archive="bc1a738c4a164187038f400fea892141968278c6a118b98b5b646b41d11d311a",
        tree="d2e73729a1bd0c77cb71fce18e794a1c4723286a8480725f7d8ed35fb1876583"))

valid(path, digest) = isfile(path) && bytes2hex(open(SHA.sha256, path)) == digest

# Only install a complete, verified file. A failed transfer leaves the old
# file untouched. Both network responses and files from a mirror are checked.
function install(writefile, path, digest)
    valid(path, digest) && return path
    isdir(path) && error("expected a file at $path")
    mktempdir(mkpath(dirname(path))) do tmp
        staged = joinpath(tmp, basename(path))
        writefile(staged)
        valid(staged, digest) || error("SHA-256 mismatch for $path")
        mv(staged, path; force=true)
    end
    return path
end

function fetch_asset(root, file, digest, url=WEB * file)
    install(joinpath(root, file), digest) do staged
        mirror = get(ENV, "SVM_ASSET_MIRROR", "")
        if !isempty(mirror) && isfile(joinpath(mirror, file))
            println("Copying $file from local mirror")
            cp(joinpath(mirror, file), staged)
        else
            println("Downloading $file")
            Downloads.download(url, staged)
        end
    end
end

function gunzip(f, path)
    open(path) do input
        stream = GzipDecompressorStream(input)
        try
            f(stream)
        finally
            close(stream)
        end
    end
end

function install_gzip(root, file, compressed, digest)
    install(joinpath(root, file), digest) do staged
        archive = fetch_asset(root, file * ".gz", compressed)
        gunzip(archive) do stream
            open(out -> write(out, stream), staged, "w")
        end
    end
end

function install_mujoco(root)
    # Only the native library and its license files are needed from the wheel.
    files = (
        ("mujoco/libmujoco.so.3.16.0",
         "d89b5532a1ec9c4ca8744449d648233a2f7ae5d9e7b2ccddd692e11955f6cb04"),
        ("mujoco-3.16.0.dist-info/licenses/LICENSE",
         "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
        ("mujoco-3.16.0.dist-info/licenses/LICENSES_THIRD_PARTY.md",
         "aec5167579b94d6926340175b4f764b5159f4933657556d89bbfb8238d3b3eb8"))
    target(name) = joinpath(root, "mujoco", basename(name))
    all(valid(target(name), sha) for (name, sha) in files) && return
    path = fetch_asset(root, "mujoco.whl",
        "a9ea38656fc75d9a6575b5fa7350882dc39461cb655e4ae8027ec58fda6245e1", WHEEL)
    zip = ZipArchives.ZipReader(read(path))
    for (name, sha) in files
        install(target(name), sha) do staged
            write(staged, ZipArchives.zip_readentry(zip, name))
        end
    end
end

# This also checks already extracted clips, including split membership.
function clip_digest(folder)
    listing = IOBuffer()
    for split in ("train", "test")
        dir = joinpath(folder, split)
        isdir(dir) || return ""
        for name in readdir(dir)
            endswith(name, ".npz") || continue
            write(listing, split, "/", name, UInt8(0), open(SHA.sha256, joinpath(dir, name)))
        end
    end
    return bytes2hex(SHA.sha256(take!(listing)))
end

function install_clips(root, set)
    dst = joinpath(root, set.folder)
    clip_digest(dst) == set.tree && return
    if isdir(dst) && !isempty(readdir(dst))
        error("unverified clip folder $dst. Move it aside before reinstalling")
    end
    url = "https://drive.usercontent.google.com/download?id=$(set.id)&export=download&confirm=t"
    archive = fetch_asset(root, set.folder * ".tar.gz", set.archive, url)
    mktempdir(root) do tmp
        gunzip(stream -> Tar.extract(stream, tmp), archive)
        staged = joinpath(tmp, set.folder)
        clip_digest(staged) == set.tree || error("clip verification failed for $dst")
        isdir(dst) && rm(dst)  # only an empty directory
        mv(staged, dst)
    end
end

function main(args)
    all(name -> haskey(CLIPS, name), args) || error("usage: download.jl [php5] [parkour16]")
    root = abspath(get(ENV, "SVM_ROOT", joinpath(@__DIR__, "..", "assets")))
    fetch_asset(root, "meta.json", "b9cf9b0ba77c8257fca1ad96237635a37e997bb0e3634ad5337f69cdea34dd9e")
    fetch_asset(root, "parity.json", "fc1581eb1bd1e685f0f24880b8a4f98b0aff5cc584cba9a1d68ade1b2c7d874b")
    fetch_asset(root, "robot.bin.gz", "d43c776d89a8c6fa7b71ba64c7426c5575709e63a27ceecf97f1ae5711ad7a97")
    install_gzip(root, "courses.json",
        "2f23cf73323f9dc0218381416b0be64be4285d2c71d0fb71e116d185eedd6923",
        "ff0efb2a2e3cbe52d427b12322207ccc537dae9ab6000b421a92c38fa9bc100a")
    install_gzip(root, "model.mjb",
        "d5e0cf7e4225d1007ebc33d760638c07c8a63b0cc9d167a1f98d6203f25c70c9",
        "c13f439dcc28fd410bb8b190b35bb1140dae92090480fd1324286629b3b94eed")
    install_gzip(root, "policy.f32.onnx",
        "af2de83dec47b4f4fe1fd94c9c7553a125b73c31a98b9dff0c7e7a6091cf2555",
        "e2c855c0416d7a5daa82840789cee4f6216c9dd6bd1a5e42e01081bb34bf7985")
    install_mujoco(root)
    for name in args
        install_clips(root, CLIPS[name])
    end
    println("Verified assets in $root")
end

main(ARGS)
