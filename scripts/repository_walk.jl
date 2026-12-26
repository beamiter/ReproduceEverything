# Prune the same generated directories as source_snapshot in check_all.py.
# The same names elsewhere can contain project sources.
function prune_generated_dirs!(names, root, directory)
    generated = (".git", ".julia", ".upgrade_loop", ".venv", "depot",
                 "__pycache__", ".cuda-toolkit", "artifacts")
    package = relpath(directory, root)
    if package == "motion"
        generated = (generated..., "runs")
    elseif package in ("unitree", "rpl", "supervisualmimic", "holosoma", "mimicnow")
        generated = (generated..., "assets", "runs", "lib")
    end
    return filter!(name -> !(name in generated), names)
end
