# 审计与升级记录（2026-10-21）

> 历史记录：本文针对原main基线16404ed及本地交付39e798b；master后续已有模块迁移，当前路径与验证范围以[master整合说明](MASTER_INTEGRATION.md)为准。

## 基线与隔离

- 用户仓库：<https://github.com/beamiter/juliafun>。
- 基线：`16404ed96283379f67693bb27411867f05fcdb49`（`origin/main`，提交标题 `update`）。
- 独立克隆：`/home/ubuntu/Documents/Codex/2026-10-21/task-3/juliafun`。
- 工作分支：`codex/audit-upgrade-20261021`。克隆后 `git status --short` 为空，未复用其他任务目录，未改动用户原有 checkout。
- 仓库与目录祖先均未发现 `AGENTS.md`。77 个跟踪文件；README 仅有标题；无根 Project.toml、标准测试目录或 CI。
- 本仓库实际是 Julia/Pluto 算法实验集，包含车辆动力学与约束优化、A* / Voronoi / jerk 轨迹规划、强化学习、Transformer、扩散/流匹配、BEV 与端到端驾驶，不是单一产品或 Julia 分形工具。
- 可用运行时：现有 Julia 1.12.6，直接使用已安装二进制；所有 Julia 写缓存设到独立 `/tmp/juliafun-depot`。不安装/重启软件，不更改凭证或安全设置。

## 可执行基线

命令：`julia --startup-file=no runtests.jl`。退出码 **1**：`Package Altro not found`；日志见 `evidence/baseline-tests.log`。原入口实际上加载绘图库并执行 `loop_for_test()` 的 30 轮求解/绘图，真正的 `@test` 断言全部注释；不能将其称为通过的自动化测试。

## 已确认问题与本轮实施范围

1. **架构/依赖边界**：从原 notebook/脚本中抽出可单独加载的纯数值核心，建立无第三方运行依赖的 Julia 包；原 notebook 保留原路径、Pluto cell 和独立环境，通过薄包装复用核心。重型训练/可视化不进入包加载或默认测试。
2. **边界采样**：原实现按最近顶点启发式选段，误以轨迹样本数判断线段端点；每个样本构造两个 `Vector{Any}` 距离数组。替换为真实点到线段投影距离、稳定 tie-break、输入验证及类型明确的扫描；保留返回的两组 `[x1,y1,x2,y2,length]` 格式。用回归和同输入基准给出证据。
3. **轨迹辅助函数**：核实并修复旋转写别名、全局加速度输入修改、waypoint 多维演化、分段 jerk 简化和构造器空实现，明确支持的输入形状。完整 TOPP/符号求解器含未实现部分，保持研究状态，不宣称补全。
4. **车辆数值正确性**：验证 CG 侧滑角公式及椭圆约束解析 Jacobian，并用物理参考值和独立中心差分验证。
5. **学习实验**：修复可被独立执行证明的 time embedding 最小维度/CUDA 可选性、Qwen padding 优先级缺陷，核实并修正 Flux attention 构造关键字；GPU 训练和大型权重下载不作为已验证能力。
6. **体验、测试、CI 与文档**：提供明确的无 GPU 快速开始、示例、API/目录/运行边界说明，标准 Test 回归、全仓库解析与 Pluto 环境检查，以及 Julia 版本矩阵 CI。保留原交互车辆 demo 作为显式示例入口。

优先正确性与可运行性；不全仓库机械格式化，不统一不同 notebook 的互不兼容依赖，不改写未经运行验证的模型，不据静态代码声称性能提升。模块独立并行审计，文件所有权明确，最终统一集成、测试、提交。

## 已完成实现

| 领域 | 确定问题 | 本轮修复 |
| --- | --- | --- |
| 模块边界 | 计算定义与训练、绘图、数据导入耦合；重复 helper 漂移 | 根 `Project.toml` 与 `src/JuliaFun.jl`，按 Geometry / Vehicle / Trajectory / Learning 拆分四个纯数值模块。修复接回实际原始脚本/Notebook，不仅新增平行实现。核心零第三方运行依赖。 |
| 几何采样 | 最近顶点可能漏掉实际最近线段；拿样本数当顶点数；距离数组装箱 | 遍历真实投影距离、稳定等距规则、跳过重复点、校验非有限/退化/形状输入，直接扫描并预分配类型明确的结果容器。原结果布局不变。 |
| A* 节点身份 | `==` 仅比较 hash，合法碰撞会把不同节点合并 | 比较原有 t/s/v 量化键并明确 `isequal`；保留原离散策略。强制碰撞时原版 Set 只留1个节点，修复后保留2个。未改变启发式或搜索策略。 |
| 车辆动力学 | CG 侧滑角将 δ 当作 tan(δ) | 正确使用 `atan(lr*tan(δ), L)`，5/6 状态模型调用同一核，补车辆尺寸验证。 |
| 约束正确性 | 椭圆梯度漏半轴因子、偏置 θ 导数符号错误；线性约束原地函数不写输出；copy 类型变量未绑定；自定义索引无效 | 修复实际 RD 方法；中心差分校验上下边界、非连续索引与复用非零缓冲区。保留原类型与接口，避免强制 Float64 残差。 |
| 状态与分段轨迹 | 旋转/加速度/路点函数隐式改输入；3D 路点失败；jerk 简化/构造器报错或无结果 | 非破坏式返回、二维/三维目标演化、线性遍历合并常 jerk，正确 time/jerk named tuple；两份 TOPP notebook 共用核心。 |
| 学习实验 | 2维时间编码 NaN；无CUDA路径引用未定义 CuArray；Qwen padding 优先级错误；Flux `nhead` 关键字错误 | 两个 rectified-flow 复用设备无关时间编码，保护可选 CUDA 分支；Qwen 明确布尔括号；trajectory encoder 使用 `nheads`。 |
| 运行体验 | README 无运行说明；默认测试入口启动绘图；数据读取依赖 cwd | 中文快速开始、API/目录导航、62份笔记本环境地图、CPU demo；保留原车辆 demo 到 `examples/bicycle_demo.jl`；车辆样本数据使用源码相对路径。 |
| 测试与 CI | 无可运行断言、无CI、无性能基线 | 标准 `Test`、数学参考/中心差分/生产函数提取回归、全仓库解析/Pluto元数据检查，Julia 1.10/1.12只读权限 CI；可重跑的 Git 基线对照和采样基准。 |

详细数值依据见 [车辆报告](vehicle-audit.md)、[TOPP报告](topico-audit.md)、[学习实验报告](learning-audit.md)。62份 notebook 的58份内嵌项目/锁环境均纳入 TOML 解析检查；没有将这些独立依赖树或锁版本强行升级合并。

## 验证证据与重现

运行时使用 `/home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia`；命令前均设置 `JULIA_DEPOT_PATH=/tmp/juliafun-depot:/home/ubuntu/.julia`，只在临时 depot 写缓存。报告命令中的 `julia` 代表该现有二进制。

| 命令 | 结果/证据 |
| --- | --- |
| 基线 `julia --startup-file=no runtests.jl` | 退出1，缺Altro；`evidence/baseline-tests.log`。 |
| `julia --startup-file=no --project=. runtests.jl` | **813/813通过**，详见 `evidence/final-tests.log`。 |
| `JULIA_PKG_OFFLINE=true julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'` | 标准隔离包测试 **813/813通过**，详见 `evidence/pkg-test.log`；不需要下载外部包。 |
| `julia --startup-file=no --project=. examples/core_demo.jl` | CPU示例通过，见 `evidence/core-demo.log`。 |
| `julia --startup-file=no --project=. scripts/notebook_inventory.jl --check` | 62份索引保持一致，见 `evidence/inventory-check.log`。 |
| `julia --startup-file=no --project=. benchmarks/regressions.jl` | 从不可变基线Git对象加载实际旧函数，重现旋转、输入修改、多目标、CUDA、Qwen、A*和梯度问题；修复值见 `evidence/regressions.log`。 |
| `julia --startup-file=no --project=. benchmarks/sampler.jl` | 同进程同输入同输出采样比较，见 `evidence/sampler-benchmark.log`。 |
| `git diff --check` | 通过。 |

车辆约束测试执行从生产文件提取的实际函数体，提供窄化的类型/分派数学适配器；这不是 RobotDynamics/Altro 的真实集成测试。Qwen和attention构造测试验证实际包装函数及关键字边界，不运行 Reactant 或 Flux 全模型。静态解析与 TOML 合法性也不等于 notebook 运行成功。CI 文件已提交，但因未推送，远端 CI 未运行；Julia 1.10 只在配置矩阵中，本机实际执行版本为1.12.6。

### 数值正确性对照

同状态、同约束、中心差分 `h=1e-6`，解析梯度最大绝对误差：

| 约束 | 基线 | 修复后 |
| --- | ---: | ---: |
| 椭圆 | 3.272473961 | 7.61493e-10 |
| 偏置椭圆 | 15.03919468 | 2.34478e-9 |
| 自定义索引线段 | 0.8 | 1.99040e-10 |

`rotate_state(pi/2,[1,2])` 从错误 `[2,-2]` 改为 `[2,-1]`，原输入不变；偏置线性约束原地输出由遗留 `[NaN,NaN]` 改为与非原地结果相同的 `[3.3092411234,-3.6348739023]`。时间编码2维输出从非有限改为有限。以上完整数据与异常均有复现脚本，不依赖文字推断。

### 性能对照

CPU `alderlake`，Julia1.12.6，1线程，1001个顶点、256个状态；各实现预热3次、采样15次、每次前GC，报告中位数。基线来自固定SHA，计时前严格断言两者输出完全相同；错误选段反例另列，不混入计时。

| 指标 | 基线 | 修复后 |
| --- | ---: | ---: |
| 中位耗时 | 22.374367 ms | 1.141503 ms |
| 分配字节 | 53,742,616 | 61,136 |

此轮测量约 **19.60倍**，分配下降 **99.886%**。两者仍为 `O(顶点数×状态数)` 的扫描，不宣称改善渐近复杂度；收益主要来自消除装箱距离数组、避免中间距离存储与重复扫描。该数值仅适用于本基准机器与输入，不代表完整优化器、模型训练或GPU性能。

## 兼容性与剩余风险

- 保留原 notebook 文件、嵌入环境和 cell ID；原公共 helper 名称和结果布局保留。修复后的非 `!` 变换不再隐式改输入，依赖旧意外副作用的外部调用应接收返回值。无效输入现在提前抛明确异常。
- 原 `runtests.jl` 变为真正的非交互回归入口；原车辆求解/绘图程序保留到 `examples/bicycle_demo.jl`。根项目只负责轻量数值核，重型示例继续要求其独立环境；本轮未安装缺少的Altro/RD依赖。
- 未运行真实 RobotDynamics/TrajectoryOptimization/Altro 求解、自动微分集成、车辆闭环仿真或绘图。数值梯度修复有充分局部证据，不能据此宣称全局收敛或轨迹可行性已验证。
- `topico.jl` 的完整求解器还有 `evaluate_to_time`、同步等占位/TODO；`totg*` 为符号/数值实验。未宣称完整最优轨迹工具已补全。
- A* 保留原量化 t/s/v 身份，仍不包含加速度；`reach_goal` 按固定时间/里程上限而非传入goal判定，且使用加权启发式。需要明确任务定义与搜索回归后，再评估状态近似和最优性；本轮只修hash碰撞身份。
- `voronoi.jl` 依赖较旧 Delaunay/Meshes 的内部字段和可视化接口；仅做语法/环境检查，未运行绘图或强行升级锁定依赖。
- 车辆实验中的部分状态边界添加被注释，warm-start会跳过部分障碍约束；这些是策略/实验设计问题，未在缺少完整求解基线时擅自启用。
- `e2e/trajectory_encoder.jl` 的padding mask尚未进入attention；`temporal_transformer.jl`有未使用有效性参数与写死网格尺寸。GPU rectified-flow的平滑损失在return后不可达，单样本标准差可NaN。更多细节与验证条件见学习报告；未在无数据/GPU基线时改变学习目标。
- 未运行CUDA设备广播/反向、真实数据训练、Qwen权重下载/Reactant编译或Pluto浏览器交互；不声称模型质量、GPU性能或所有研究脚本均可运行。部分notebook无嵌入项目且有include自动训练行为，已在索引/文档标明。

## 本地交付与建议发布方式

完成后仅在 `codex/audit-upgrade-20261021` 创建本地提交；没有推送 `main/master`、创建PR或更改远端。完整提交SHA与最终工作区状态记录于任务目录外层 `DELIVERY.md`，避免在提交中自引用SHA；也可在此独立克隆执行 `git rev-parse HEAD`。

建议由用户复核报告与数值变化后，将该分支推送为新分支并创建PR，等待配置的1.10/1.12 CI及有真实数据/求解器/GPU环境的补充验证，再合并。或者将交付提交 cherry-pick 到用户选择的分支。以上发布动作本任务均未执行。
