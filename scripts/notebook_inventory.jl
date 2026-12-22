# Generate or check the notebook environment map without executing notebooks.
using TOML
include("repository_walk.jl")

root = normpath(joinpath(@__DIR__, ".."))
rows = String[]
for (directory, directories, files) in walkdir(root)
    prune_generated_dirs!(directories, root, directory)
    filter!(d -> !(d in ("src", "test", "examples", "benchmarks", "scripts")), directories)
    for file in sort(files)
        endswith(file, ".jl") || continue
        path = joinpath(directory, file)
        source = read(path, String)
        occursin(r"^### A Pluto.jl notebook ###"m, source) || continue
        project = match(r"PLUTO_PROJECT_TOML_CONTENTS\s*=\s*\"\"\"(.*?)\"\"\""s, source)
        manifest = match(r"PLUTO_MANIFEST_TOML_CONTENTS\s*=\s*\"\"\"(.*?)\"\"\""s, source)
        deps = project === nothing ? "未内嵌项目环境" : join(sort(collect(keys(get(TOML.parse(project.captures[1]), "deps", Dict())))), ", ")
        version = manifest === nothing ? "—" : string(get(TOML.parse(manifest.captures[1]), "julia_version", "—"))
        relative = replace(relpath(path, root), '\\' => '/')
        push!(rows, "| [`$relative`](../$relative) | $version | $deps |")
    end
end
sort!(rows)
header = """
# Pluto 笔记本与环境索引

本表从源文件中的嵌入 TOML 生成，不执行 notebook。Julia 列是锁文件记录的生成版本，不代表本次已运行验证。未内嵌环境的文件需自行提供其导入依赖；不同 notebook 应保持独立环境。

**共 $(length(rows)) 份现存 Pluto 笔记本。** master 已将车辆、规划、轨迹、强化学习和端到端模块迁移为普通 Julia 文件；本表仅记录仍保留的 notebook。数值核心回归在 `core/test/`，其他模块测试见 README。打开 notebook 前应先确认数据、运行预算与设备要求。

更新：`julia --startup-file=no --project=core scripts/notebook_inventory.jl`；检查：追加 `--check`。

| 路径 | 锁文件 Julia | 直接依赖 |
| --- | --- | --- |
"""
content = header * join(rows, "\n") * "\n"
destination = joinpath(root, "docs", "NOTEBOOKS.md")
if "--check" in ARGS
    isfile(destination) && read(destination, String) == content || error("notebook inventory is stale; regenerate it")
    println("Notebook inventory is current: $(length(rows)) notebooks")
else
    write(destination, content)
    println("Wrote $(length(rows)) notebook entries to docs/NOTEBOOKS.md")
end
