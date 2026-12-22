# Prune the same generated directories as source_snapshot in check_all.py.
# "runs" elsewhere can contain project sources. Only the motion package
# keeps its upstream checkouts, experiments and frozen code under this name.
function prune_generated_dirs!(names, root, directory)
    generated = (".git", ".julia", ".upgrade_loop", ".venv", "depot",
                 "__pycache__", ".cuda-toolkit", "artifacts")
    motion = directory == joinpath(root, "motion")
    return filter!(name -> !(name in generated || (motion && name == "runs")), names)
end
