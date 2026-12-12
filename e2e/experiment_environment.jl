"""Copy the E2E project and its Julia 1.12 manifest into an experiment archive."""
function archive_carla_environment(project, destination)
    versioned = joinpath(project,"Manifest-v1.12.toml")
    manifest = isfile(versioned) ? versioned : joinpath(project,"Manifest.toml")
    files = (joinpath(project,"Project.toml"),manifest)
    all(isfile,files) || throw(ArgumentError("missing Julia project or manifest in $project"))
    targets = map(path -> joinpath(destination,basename(path)),files)
    any(ispath,targets) && throw(ArgumentError("Julia environment already archived"))
    mkpath(destination)
    foreach(cp,files,targets)
    return targets
end
