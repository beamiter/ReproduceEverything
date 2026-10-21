# 学习模型与实验笔记本审计（2026-10-21）

> 历史记录：本文针对原main基线16404ed及本地交付39e798b；master后续已有模块迁移，当前路径与验证范围以[master整合说明](MASTER_INTEGRATION.md)为准。

## 实际用途与依赖边界

审读了 `rl/` 的表格 Q-Learning/SARSA、DQN/C51/n-step、PPO，`dl/` 的 Transformer 系列，`diffusion/` 的 rectified-flow/flow-matching 轨迹模型，`e2e/` 的轨迹编码器、时空 Transformer 和完整管线，以及 `exp/` 的 CNN、DDIM、Flow Matching、Qwen3。它们是教学/研究实验，既有可独立运行的 Pluto 单元，也有带数据下载、模型编译、训练和绘图副作用的顶层执行单元，并非已经组合成生产服务的统一模型库。

多数笔记本已带 `PLUTO_PROJECT_TOML_CONTENTS` 与 `PLUTO_MANIFEST_TOML_CONTENTS`，例如 Qwen3 有自己的 Reactant/Lux/Tokenizer 环境，轨迹编码器有 Flux/NNlib 环境。**不能将这些不同版本的环境强行合并到核心包的 Project.toml**，也不能以核心测试通过声称训练实验全部通过。本文所改笔记本保留其嵌入环境、单元 ID 和示例入口。

## 已验证并修复

| 问题 | 基线证据 | 修复及覆盖 |
| --- | --- | --- |
| CPU rectified-flow 的 CUDA 可选声明失效 | 只提取原 `get_time_embedding` 和 `rectified_flow_loss`，不导入 CUDA，二者均抛 `UndefVarError: CuArray not defined` | 时间编码不引用 CUDA；两个 rectified-flow 笔记本的 loss 在 `has_cuda()` 为真后才解析 `CUDA.CuArray`。测试在没有 CUDA binding 的模块中执行实际 notebook 函数。 |
| 时间编码允许二维，但产生 NaN | 原 `emb_dim=2` 导致 `half_dim-1==0`，`all(isfinite, result)==false` | 抽取 `LearningHelpers.sinusoidal_time_embedding`；最小偶数维2使用单一频率1；拒绝零、负数和奇数维；校验 `t` 的首维为1。 |
| 重复时间编码实现与设备依赖耦合 | 原函数先分配CPU频率向量，再按 `CuArray` 分支上传 | 频率 range 与时间矩阵在同一广播表达式中融合，由数组广播决定输出设备；不导入/初始化 GPU，不创建CPU频率数组。两个 notebook 继续暴露原 `get_time_embedding(t, emb_dim)` 接口。 |
| Qwen3 padding 包装函数优先级错误 | 原 `size(x,1) + v !== nothing` 在 `v=nothing` 和矩阵两种调用下均先执行加法，实际均抛 `MethodError` | 改为 `size(x,1) + (v !== nothing)`。提取真实包装函数，用最小配置类型和尺寸捕获桩验证无新token、追加token跨512边界以及context限制三种情况。 |

额外修复 `e2e/trajectory_encoder.jl` 的 `MultiHeadAttention` 构造关键字 `nhead` → `nheads`：已核实其嵌入 Flux 0.16.x 与本机 Flux 源码的构造签名。新增2项从真实 notebook 提取构造器、通过精确关键字边界适配的测试；仍未运行完整 Flux 前向或训练。

共享核保留原 Float32 频率约定。默认32维以及4、16、64维编码与原公式数值等价；Float64输入仍得到Float64输出。空 batch 得到正确的零列形状。

## 验证记录

执行环境：已有 Julia 1.12.6，未安装或更改用户软件；`JULIA_DEPOT_PATH=/tmp/juliafun-depot:/home/ubuntu/.julia` 将新缓存限制在任务临时目录。

基线复现脚本：`benchmarks/regressions.jl`（从不可变 Git 基线抽取实际原始函数，支持在修复后重新运行）。结果：

```text
CPU embedding without CUDA: UndefVarError (`CuArray` not defined)
Legacy emb_dim=2 all finite: false
CPU loss without CUDA: UndefVarError (`CuArray` not defined)
Qwen padding v=Nothing: MethodError
Qwen padding v=Matrix{Int64}: MethodError
```

独立测试命令（从仓库根目录）：

```sh
JULIA_DEPOT_PATH=/tmp/juliafun-depot:/home/ubuntu/.julia \
  /home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia \
  --startup-file=no -e 'using Test; include("src/learning.jl"); using .LearningHelpers; include("test/test_learning.jl")'
```

结果：时间编码17项、无CUDA的notebook函数路径6项、Qwen padding包装3项，**当时共26项通过**；补充构造器回归2项后为28项。测试仅提取所需定义，避免全文 `include` 触发训练、读取私有轨迹数据或下载模型权重。

未运行 GPU 前向/反向传播、完整训练、Qwen3权重加载、Reactant编译或真实数据集训练；未宣称模型质量或 GPU 性能改善。GPU设备保持依赖标准数组广播/拼接协议，仍需在实际 CUDA 环境做端到端验证。本轮性能对比由仓库主审计中的几何采样基准负责，本文没有独立的性能提升主张。

## 后续明确风险（未在本轮修改）

- `e2e/trajectory_encoder.jl` 的 `TransformerEncoderLayer` 接收 `mask` 却没有将其传给 `m.mha`；调用方也不传 mask，padding仅在最后池化阶段剔除，因此 padding 特征可能已影响有效 token 的注意力输出。需要可变有效长度/污染 padding 的对照回归，再修改 attention mask 及全 padding 行行为。
- `e2e/temporal_transformer.jl` 的 `seq_valid` 参数没有使用，BEV网格数写死为640；短序列和缺帧数据需要显式契约及测试。
- `diffusion/rectified_flow_gpu.jl` 的 `rectified_flow_loss` 在 `return loss_flow` 后仍计算 `loss_smooth`；该代码不可达，`λ_smooth` 参数目前不生效。恢复正则化会改变学习目标，不宜在缺少训练基线和数据时悄然开启。
- CPU rectified-flow 的样本标准差按样本维计算；只有一条轨迹时，`std` 的默认校正会产生NaN，后加1e-6无法修复。需要明确最低样本数或采用与任务一致的方差定义。
- flow-matching gpu v1/v2/v3仍各自保留旧时间编码实现，最小维数和奇数维输入风险需要逐版迁移；它们要求CUDA，本轮仅复用两个已验证rectified-flow入口。
- `exp/flow_matching.jl` 使用 `if true || (abspath(PROGRAM_FILE) == @__FILE__)`，全文 `include` 会无条件运行训练/参数解析；多处 notebook 也在顶层启动训练。核心包不包含这些文件，统一“无副作用加载”边界后仍应分别保留Pluto交互运行入口。
- DQN系列重复各自定义环境、replay buffer和训练入口；未在缺少训练回归的情况下大范围去重或替换算法。表格 Q-Learning 的终止状态不bootstrap逻辑以及 Transformer 系列的 `key×query` 分数布局下 `tril` 因果mask方向均已检查，没有将它们误报为缺陷。
