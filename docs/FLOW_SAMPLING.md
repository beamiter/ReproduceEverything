# 流匹配的批次、重放与固定步长积分

训练目标和噪声使用相同形状。最后一维是批次，每个样本使用一个时间。
若输入有 `B` 个样本，可以传长度为 `B` 的向量、`1 × B` 行矩阵，
或带更多前导单例维度的数组。单个时间的取值范围为 [0,1]。

## 接口对照

| 模块 | 构造训练样本 | 显式抽样 | 固定步长接口 | 场接收的时间 |
| --- | --- | --- | --- | --- |
| [diffusion](../diffusion/diffusion_final.jl) | `rf_batch_sample` | `noise` 先乘 `sigma`，时间为 `times` | `integrate_field(f,x; K,method)` | 一行时间 |
| [exp](../exp/exp_final.jl) | `flow_matching_pair` | `noise`、`times` | `integrate_flow(f,x; steps,method)` | 标量 |
| [e2e](../e2e/e2e_final.jl) | `sample_optimal_transport` | `noise`、`times` 转为 Float32 | `integrate_velocity(f,x,encoding; n_steps,method)` | Float32 向量 |

- `rf_batch_sample` 训练批次为矩阵，返回 `(z0,t,xt)`。直接使用
  `rf_interpolate` 时可在高维数组上按最后一维插值。
- `flow_matching_pair` 返回含 `input`、`times`、`target_velocity`、
  `noise` 的命名元组。原来的逐特征时间网格仍有效，网格需与数据同阶，
  最后一维相同，其余维度为 1 或对应的特征维数。
- `sample_optimal_transport` 返回 `(xt,velocity,t,x0)`。轨迹模型的
  `flow_matching_loss` 与世界模型的 `world_matching_loss` 都能重放。
  轨迹噪声在模型归一化空间中给定。
- 三个抽样器在两项输入都显式给定时都不消耗随机数。只传一项时另一项
  仍然按默认分布抽取。跨模块比较可统一使用 Float32、`sigma=1`。
  复用同一个随机种子本身无法保证不同接口或不同版本的抽样顺序相同。

## 单步检查

下例在仓库根目录、已初始化的 `exp` 环境中运行。特征维度是 1，
批次为 3，时间向量必须沿着列展开。

```julia
include("exp/exp_final.jl")
using .JuliaFunExperiments, Random
rng = MersenneTwister(42)
data = Float32[2 4 6]
noise = Float32[-2 -2 -2]
times = Float32[0,0.5,1]
sample = flow_matching_pair(rng,data;noise,times)
@assert sample.input == Float32[-2 1 6]
@assert sample.target_velocity == Float32[4 6 8]
@assert size(sample.times) == (1,3)
```

修正前，Julia 的低维数组广播会把 `1 × 3` 的目标和长度 3 的时间
向量组合成 `3 × 3`。若输入恰为方阵，结果形状看似正常，时间却作用在
特征轴。例如时间向量为 `[0,1]` 时，应该用第一列噪声与第二列目标拼合。

## 积分契约

每次求值的速度都必须与当前状态完全同形，缺少批次维会抛出
`DimensionMismatch`。向量场可以反复返回同一个工作数组，但不能
原地改写传入状态。Euler、Heun、中点和经典 RK4 每步分别需要
1、2、2、4 次求值。Heun 和 RK4 会保存后续求值仍需使用的斜率。

`diffusion` 和 `exp` 使用[同一个固定步长实现](../shared/flow_steps.jl)，
Float16 初始状态使用 Float32 累加。E2E 沿用批量时间向量和独立的
场景编码。它的源码仍收录在 `e2e/` 内，已有的实验归档可以继续按目录
记录输入。需要自适应步长、反向求解或按时刻输出时，参见
[扩散模块的自适应积分说明](../diffusion/OPTIMIZATION_REPORT.md)。

## 跨模块对照

初始化 `e2e` 和 `exp` 环境后，可执行以下离线检查。脚本加载各模块，
不会启动仿真器或下载模型。

```sh
julia --startup-file=no --project=e2e benchmarks/flow_consistency.jl --stress
python3 scripts/check_all.py --only flow_consistency --output /tmp/juliafun-flow-check
```

[对照脚本](../benchmarks/flow_consistency.jl)逐元素计算 Float64 参考值。
Julia 1.12.6 下的两万批测试覆盖一至五维状态，Float32 插值最大绝对误差
为 3.69e-7 以内。显式时间、输入和噪声的梯度与解析导数相符。

另外给定逐元素线性场 `x′ = a x + b t`，用步长 1/8 连续积分八步。
单步对初态的导数等于该方法在 `a/8` 处的稳定多项式。将多项式的八次方
与三个接口的反向梯度比较，取 `abs(误差)/(1+abs(参考值))` 的最大值。
Euler、Heun、中点、RK4 分别为 7.27e-8、9.33e-8、9.41e-8、1.54e-7
以内。检查在 CPU 上执行。
