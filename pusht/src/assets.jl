const ASSETS = normpath(joinpath(@__DIR__, "..", "assets"))
const CHECKPOINT = joinpath(ASSETS, "transformer.ckpt")
const DEMOS = joinpath(ASSETS, "pusht.zip")
const CHECKPOINT_SHA = "fa302d345467ef5927d60f3fd7cdd222e1ee8fda52216ca64323a08e2ce700a8"
const DEMO_SHA = "63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9"
const LIB = joinpath(ASSETS, "libchipmunk.so")

function verified_zip(path, sha)
    isfile(path) || error("Missing $path. Run scripts/setup.jl first.")
    bytes = read(path)
    bytes2hex(SHA.sha256(bytes)) == sha || throw(ArgumentError("SHA-256 mismatch for $path"))
    ZipArchives.ZipReader(bytes)
end
