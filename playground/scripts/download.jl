# julia --project=playground playground/scripts/download.jl
using PlaygroundSim
import Downloads, SHA, ZipArchives

const PG = "https://raw.githubusercontent.com/google-deepmind/mujoco_playground/" *
    "f295d3dd9d63c4f32fa79abc0a7e11e0da05c0a4/rss2025/mujoco_playground/"
const MG = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/" *
    "1b86ece576591213e2b666ebf59508454200ca97/"
const WHEEL = "https://files.pythonhosted.org/packages/27/45/" *
    "f59df4d11130799bbded258ead963d7d58c93430b90ad93fc4b109e90179/" *
    "mujoco-3.3.7-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
const WHEEL_SHA = "1afdf8880badccc6fdbef33e09967b6d8feeed3b951da881c4cc41addd1ecde9"
const LIB_FILES = [
    ("mujoco/libmujoco.so.3.3.7", PlaygroundSim.LIB_SHA),
    ("mujoco-3.3.7.dist-info/licenses/LICENSE", "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    ("mujoco-3.3.7.dist-info/licenses/LICENSES_THIRD_PARTY.md", "62547d50857e51b2021f0df550982a6829954668ba4765b7739344a7e2386941")]

valid(file, sha) = isfile(file) && bytes2hex(open(SHA.sha256, file)) == sha

function install(writefile, path, sha)
    valid(path, sha) && return
    mktempdir(mkpath(dirname(path))) do tmp
        staged = joinpath(tmp, basename(path))
        writefile(staged)
        valid(staged, sha) || error("SHA-256 mismatch for $path")
        mv(staged, path; force=true)
    end
end

function download(url, path)
    retry(Downloads.download; delays=ExponentialBackOff(n=3))(url, path)
end

# Resolve the VFS paths against the on-disk tree. In Go1, meshdir would
# otherwise also change the hfield directory. Hash the installed XML.
function resolve_paths!(path)
    xml = replace(read(path, String),
        "../../../../external_deps/mujoco_menagerie/" => "../../../../../mujoco_menagerie/",
        " meshdir=\"../../../../../mujoco_menagerie/unitree_go1/assets\"" => "",
        "file=\"../../../../mujoco_menagerie/unitree_go1/assets/" =>
        "file=\"../../../../../mujoco_menagerie/unitree_go1/assets/")
    write(path, xml)
end

function setup(root)
    println("Installing verified assets under $root")
    asyncmap(PlaygroundSim.ASSETS; ntasks=8) do entry
        sha, name, source = entry
        base = startswith(name, "mujoco_menagerie/") ? MG : PG
        install(joinpath(root, name), sha) do file
            download(base * source, file)
            endswith(name, ".xml") && resolve_paths!(file)
        end
    end
    target(name) = joinpath(root, "mujoco", basename(name))
    if !all(valid(target(name), sha) for (name, sha) in LIB_FILES)
        mktempdir() do tmp
            path = joinpath(tmp, "mujoco.whl")
            download(WHEEL, path)
            valid(path, WHEEL_SHA) || error("MuJoCo wheel SHA-256 mismatch")
            zip = ZipArchives.ZipReader(read(path))
            for (name, sha) in LIB_FILES
                install(target(name), sha) do staged
                    write(staged, ZipArchives.zip_readentry(zip, name))
                end
            end
        end
    end
    println("Verified $(length(PlaygroundSim.ASSETS)) assets and MuJoCo 3.3.7")
end

setup(assets_root())
