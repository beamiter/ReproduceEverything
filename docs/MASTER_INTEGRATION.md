# master 整合与发布验证（2026-10-21）

用户在原本地交付完成后明确授权直接推送 `master`，要求保留远端更新、正常快进发布并等待CI。未改变默认分支或仓库安全设置。

## 发布前核对

- origin 的fetch/push地址均为 `https://github.com/beamiter/juliafun.git`。
- 本地交付完整SHA：`39e798bcd722b78681e5fe000ebebba87f3e4aa6`；发布前工作区干净。
- 远端默认HEAD仍为 `main`：`16404ed96283379f67693bb27411867f05fcdb49`。
- 目标 `master`：`ea9a81f12f46f4326bad6f62d5db0d9b4c5c9717`，在共同基线之后有29个提交；与原交付分支已分叉。
- 使用普通合并保留两侧历史；不使用reset/强推/覆盖提交，也不重建凭证。

## 冲突处理与兼容性

现有master已经把旧notebook迁移为 `bicycle/`、`astar/`、`traj/`、`embedding/`、`rl/`、`dl/`、`e2e/` 等模块。这些接口及其环境、测试、图表全部保留。逐项核验发现，现役模块已经包括正确CG侧滑角、椭圆导数、真实线段采样、按t/s/v/a量化的A*身份、非破坏式轨迹变换；不以本轮较小的helper替换更完整的模块。

| 冲突或变化 | 处理 |
| --- | --- |
| 根Project与环境冲突 | 根 `Project.toml` / `Manifest.toml` 与旧master逐字节一致；原求解器环境不变。独立轻量 `JuliaFun` 包移到 `core/`，命令使用 `--project=core`。 |
| 旧车辆/A*/TOPP/E2E notebook被master删除 | 尊重删除，不恢复旧根文件或shim。原交付仍可从Git提交/bundle恢复。轻量回归改测公开数值API；现役模块继续使用原生测试。 |
| Qwen两侧都修了padding括号 | 保留master更严格的上下文/尺寸验证与排版；回归改为验证超上下文会抛错。 |
| rectified-flow两侧修改 | 保留master已启用的平滑损失与其他检查，同时保留本轮无CUDA的时间编码和分支保护；notebook引用改到 `core/src/learning.jl`。新增真实平滑函数CPU路径回归。 |
| 原813项中的旧文件适配/元数据检查 | 不伪称迁移后仍有同样的813项；删除已不存在入口的适配测试，改为456项core与当前仓库静态检查，加现役embedding60项、diffusion67项。 |
| 历史性能/缺陷证据 | 保留原报告与日志并加历史标记；基准脚本明确比较旧main基线与原39e交付，不用于声称现役master规划器性能。 |
| README | 保留现役master所有模块运行说明，新增独立core命令与验证边界。 |

新静态检查发现现有master四份exp notebook的CLI guard无法解析：裸 `@__FILE__` 吞入后续三元运算。仅为 `conv_vae.jl`、`grpo.jl`、`ppo.jl`、`rainbow.jl` 中该宏加括号，不改变训练逻辑或启动训练。

当前仍保留17份Pluto notebook；索引已重新生成。根 `runtests.jl` 随master迁移删除，轻量入口为 `core/test/runtests.jl`。

## 本地合并验证

使用现有Julia1.12.6，临时depot写缓存；未安装用户应用、未启动绘图/交互程序或下载权重。

| 命令 | 实际结果 |
| --- | --- |
| `JULIA_PKG_OFFLINE=true julia --startup-file=no --project=core -e 'using Pkg; Pkg.test()'` | 456/456通过，包含核心数学、实际notebook CPU函数和全仓库解析/Pluto/TOML检查。 |
| `julia --startup-file=no --project=embedding embedding/embedding_final_test.jl` | 60/60通过。 |
| `julia --startup-file=no --project=diffusion diffusion/diffusion_final_test.jl` | 67/67通过；纯数组模型、积分器、损失、小规模训练步骤与优化器检查，不使用GPU或外部数据。 |
| `julia --startup-file=no --project=core examples/core_demo.jl` | 通过。 |
| `julia --startup-file=no --project=core scripts/notebook_inventory.jl --check` | 17份现存notebook索引一致。 |
| `julia --startup-file=no --project=core benchmarks/regressions.jl` | 历史基线/39e交付对照可重现；不是现役求解器集成测试。 |

合并验证日志在 `evidence/master-merge-*.log`。早期 `evidence/pkg-test.log`、`final-tests.log` 与其他审计文档是原39e提交的历史证据。

## CI 范围

`.github/workflows/ci.yml` 在push触发：

- Julia1.10和1.12运行独立core包测试、CPU示例、notebook索引检查。
- Julia1.12分别运行现役embedding和diffusion两套原生CPU测试。
- checkout和测试任务仅请求 `contents: read`；不更改分支保护、Actions设置或凭证。

未把真实Altro/RD求解器、完整A*/TOPP绘图套件、GPU、Reactant、E2E完整图模型或长时训练列为已验证。它们保持原有环境和入口，需专门资源进行补充验证。

最终发布SHA、读回的远端HEAD、CI运行链接和真实完成状态记录在任务外层 `PUBLISH_RESULT.md`，避免文档自引用提交SHA或为了填入CI结果不断触发新一轮CI。
