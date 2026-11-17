# Pluto 笔记本与环境索引

本表从源文件中的嵌入 TOML 生成，不执行 notebook。Julia 列是锁文件记录的生成版本，不代表本次已运行验证。未内嵌环境的文件需自行提供其导入依赖；不同 notebook 应保持独立环境。

**共 18 份现存 Pluto 笔记本。** master 已将车辆、规划、轨迹、强化学习和端到端模块迁移为普通 Julia 文件；本表仅记录仍保留的 notebook。数值核心回归在 `core/test/`，其他模块测试见 README。打开 notebook 前应先确认数据、运行预算与设备要求。

更新：`julia --startup-file=no --project=core scripts/notebook_inventory.jl`；检查：追加 `--check`。

| 路径 | 锁文件 Julia | 直接依赖 |
| --- | --- | --- |
| [`ankle/parallel_ankle.jl`](../ankle/parallel_ankle.jl) | — | 未内嵌项目环境 |
| [`diffusion/flow_matching_gpu_v0.jl`](../diffusion/flow_matching_gpu_v0.jl) | 1.12.4 | CUDA, DelimitedFiles, DifferentialEquations, Flux, Plots, PlutoUI, Random, Statistics, Zygote, cuDNN |
| [`diffusion/flow_matching_gpu_v1.jl`](../diffusion/flow_matching_gpu_v1.jl) | 1.12.4 | CUDA, DelimitedFiles, DifferentialEquations, Flux, Plots, PlutoUI, Random, Statistics, Zygote, cuDNN |
| [`diffusion/flow_matching_gpu_v2.jl`](../diffusion/flow_matching_gpu_v2.jl) | 1.12.4 | CUDA, DelimitedFiles, DifferentialEquations, Flux, Plots, PlutoUI, Random, Statistics, Zygote, cuDNN |
| [`diffusion/flow_matching_gpu_v3.jl`](../diffusion/flow_matching_gpu_v3.jl) | 1.12.4 | CUDA, DelimitedFiles, DifferentialEquations, Flux, Plots, PlutoUI, Random, Statistics, Zygote, cuDNN |
| [`diffusion/flow_matching_raw.jl`](../diffusion/flow_matching_raw.jl) | 1.12.4 | DelimitedFiles, DifferentialEquations, Flux, Plots, PlutoUI, Random, Statistics, Zygote |
| [`diffusion/rectified_flow_cpu.jl`](../diffusion/rectified_flow_cpu.jl) | 1.12.4 | CUDA, DelimitedFiles, Flux, Plots, Random, Statistics |
| [`diffusion/rectified_flow_gpu.jl`](../diffusion/rectified_flow_gpu.jl) | 1.12.4 | CUDA, DelimitedFiles, Flux, Plots, Random, Statistics, cuDNN |
| [`exp/cnn.jl`](../exp/cnn.jl) | 1.12.6 | BFloat16s, Comonicon, ConcreteStructs, DataAugmentation, Enzyme, ImageShow, Lux, MLDatasets, MLUtils, OneHotArrays, Optimisers, Printf, ProgressTables, Random, Reactant, Statistics |
| [`exp/conv_mixer.jl`](../exp/conv_mixer.jl) | 1.12.6 | BFloat16s, Comonicon, ConcreteStructs, DataAugmentation, ImageShow, Interpolations, Lux, MLDatasets, MLUtils, OneHotArrays, Optimisers, Printf, ProgressTables, Random, Reactant, Statistics |
| [`exp/conv_vae.jl`](../exp/conv_vae.jl) | 1.12.6 | ConcreteStructs, DataAugmentation, Enzyme, ImageShow, Images, Lux, MLDatasets, MLUtils, OneHotArrays, Optimisers, Printf, Random, Reactant, Statistics |
| [`exp/ddim.jl`](../exp/ddim.jl) | 1.12.6 | ArgParse, ConcreteStructs, DataAugmentation, DataDeps, Dates, Enzyme, FileIO, ImageCore, ImageIO, ImageShow, JLD2, JpegTurbo, Lux, MLUtils, OhMyThreads, Optimisers, ParameterSchedulers, PlutoUI, Printf, ProgressTables, Random, Reactant, Statistics, TensorBoardLogger |
| [`exp/flow_matching.jl`](../exp/flow_matching.jl) | 1.12.6 | ArgParse, ConcreteStructs, DataAugmentation, DataDeps, Dates, Enzyme, FileIO, ImageCore, ImageIO, ImageShow, JLD2, JpegTurbo, Lux, MLUtils, OhMyThreads, Optimisers, ParameterSchedulers, PlutoUI, Printf, ProgressTables, Random, Reactant, Statistics, TensorBoardLogger |
| [`exp/grpo.jl`](../exp/grpo.jl) | — | 未内嵌项目环境 |
| [`exp/ppo.jl`](../exp/ppo.jl) | — | 未内嵌项目环境 |
| [`exp/qwen3.jl`](../exp/qwen3.jl) | 1.12.6 | BFloat16s, ConcreteStructs, HuggingFaceTokenizers, JSON3, LinearAlgebra, Lux, PythonCall, Random, Reactant, SafeTensors, Scratch |
| [`exp/rainbow.jl`](../exp/rainbow.jl) | — | 未内嵌项目环境 |
| [`exp/resnet20.jl`](../exp/resnet20.jl) | 1.12.6 | BFloat16s, Comonicon, ConcreteStructs, DataAugmentation, ImageShow, Lux, MLDatasets, MLUtils, OneHotArrays, Optimisers, Printf, ProgressTables, Random, Reactant, Statistics |
