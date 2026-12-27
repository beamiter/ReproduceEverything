# Diffusion / rectified-flow 内核抽出（第一刀）

## 结论

`diffusion/` 下 7 个 Pluto notebook（CPU/GPU × flow-matching/rectified-flow 多
版本）重复维护时间编码、插值、损失与采样，且夹带 Plots/CUDA/训练入口。
`rectified_flow_gpu.jl` 里 `smoothness_loss` 在 `return loss_flow` **之后**，
`λ_smooth` 从未进入梯度。

本轮先抽出 **无 Flux / 无 CUDA / 无副作用** 的纯内核 `JuliaFunDiffusion`：

```
diffusion/
  diffusion_final.jl
  diffusion_final_test.jl
  Project.toml
  OPTIMIZATION_REPORT.md
  (既有 Pluto notebook 暂留，后续轮次再删并接模型)
```

## 问题与处理

| 范围 | 原状 | 现状 |
| --- | --- | --- |
| **平滑项死代码** | `return loss_flow` 后写 `loss_smooth` | `flow_matching_objective(; λ_smooth)` 真正相加；Round 32 已同步修 `rectified_flow_gpu.jl` |
| **时间编码** | 各 notebook 复制，`emb_dim=2` 除零 | 复用 `embedding/embedding_final.jl` |
| **训练副作用** | include / cell 即训练 | 仅数学内核；模型为可调用对象 |
| **归一化** | 散落，`std .+ 1f-6` | `normalize_features` / `denormalize_features` |

## 未纳入本轮

* 完整 Adam 训练循环与 DataLoader（仍留在 Pluto）
* 删除 v0–v3 / cpu/gpu 旧 notebook
* CSV 数据集加载（依赖本机 `trajectory_data/`）

Round 24 已补 Flux-free `DenseLayer` / `FlowVectorField`，可与
`flow_matching_objective` + `euler_integrate_field` 端到端联调。

Round 26 增加 `rf_train_step!`（手写 swish 反传 + SGD），短跑 loss 下降有断言。

Round 27 增加 `rf_train!`（early-stop）。

Round 38 增加 `heun_integrate_field` / `integrate_field(; method=:euler|:heun)`，
与 `exp_final.integrate_flow` 对齐；对时间线性场 Heun 截断误差低于 Euler。

Round 60 增加 `:midpoint`（显式 RK2）与 `midpoint_integrate_field`；exp
`integrate_flow` 同步支持。线性时间场上 midpoint 与 Heun 同为精确。

Round 89 增加 `:rk4`（经典四阶 Runge–Kutta）与 `rk4_integrate_field`；
exp / e2e 同步支持。线性时间场上 RK4 与 Heun/midpoint 同为精确。

Round 98 增加 `rf_sample_times` / `rf_batch_sample(; t_dist=:logit_normal)`
（Esser/SD3 风格 logit-normal 时间采样）。

Round 47 增加 Flux-free `RFAdam`（`init_adam` / `init_adam!`），经
`rf_train_step!(…; opt=adam)` 做 bias-corrected 一阶矩更新；默认仍为 SGD。

Round 52：`rectified_flow_{cpu,gpu}.jl` 用 `RUN_RF_MAIN=false` 挡住导入即训练；
模块侧补 `copy_flow_field` / `polyak_update!`（EMA 目标网络）。

Round 70：`rf_eval_loss`（无更新前向损失，便于 EMA 监控）与 `hard_update!`。

Round 80：`rf_train!(…; ema, ema_τ)` 每步 Polyak 跟踪目标网络。

## 2026-10-26 训练目标一致性修复

此前手写 `rf_train_step!` 虽然把 `λ_smooth` 加入返回损失，却省略了其梯度：
固定噪声下，开启平滑正则会改变 loss，但 SGD/Adam 的权重更新完全相同。
现在对 XY 二阶差分逐项反传，先将平滑梯度加入输出梯度，再执行各层反传与更新。
Float64、多批次、包含非 XY 通道的案例对所有参数做中心有限差分；SGD 更新和
Adam 一阶矩均与完整目标的数值梯度一致。

同时拒绝非有限学习率/噪声尺度/正则权重、空训练批次，以及转换到实际参数类型后
溢出或下溢的学习率。Adam 的衰减率和 epsilon 在 Float32 存储转换后再次校验，
避免把接近 1 的衰减率存为 1，或把 epsilon 存为 0/Inf。无效配置在参数更新前失败。

后续完整性检查覆盖全部 Adam moment、模型权重与偏置：重置、训练、EMA/Polyak
更新会在写入前校验所有层，整数 moment 数组和不匹配的后续层不会留下部分更新。
`init_adam!` 直接复用已有数组清零，去掉了整套临时优化器分配；独立重置基准见
`benchmarks/adam_reset.jl`，性能结果及适用范围见根目录 `UPGRADE_ROUNDS.md`。

## 使用

```bash
julia --project=diffusion diffusion/diffusion_final_test.jl
```

## Batch H：低精度权重中的 Adam 设置

`_adam_update!` 在每层权重的元素类型中运算。Float16 中默认 `ε = 1f-8` 舍入为 0，零梯度元素（例如全零条件特征）得到 `m̂/(√v̂ + ε) = 0/0`；`β2 = 0.9999` 舍入为 1 时 `v̂ = 0/0`：一步训练即静默写入 NaN 权重。`init_adam`、`init_adam!` 与 `rf_train_step!` 现在在任何写入前检查 β/ε 转换到各层权重类型后的有效性；Float32 及更宽类型行为不变，Float16 模型需显式选择可表示的 ε（如 `1f-3`）。Float16 moment 仍可能下溢，纯 Float16 Adam 只适合短实验。

同批核查未发现缺陷的部分：Euler/Heun/midpoint/RK4 在非线性时变场上的实测收敛阶为 0.97/2.01/1.95/3.96；同一 RNG 下 `rf_eval_loss` 与 `rf_train_step!` 返回的更新前损失逐位相等；Adam 三步更新与手写 bias-corrected 参考的权重差为 5e-10。

## Batch J 激活函数的训练梯度

公开的 DenseLayer 构造允许指定激活函数，而旧版手写反传只区分 identity，
其余函数全部使用 swish 导数。tanh 模型能正常前向并返回有限损失，但更新方向错误。
固定 RNG 的 Float64 三样本案例中，第一层某偏置梯度为 +0.820153，
完整目标中心有限差分为 −0.061631，方向相反。

现在手写反传对 identity、swish 和 tanh 分别求导。其它 callable 仍可用于推理，
训练入口在任何权重、moment 或 step 写入之前拒绝没有实现导数的激活，
避免先更新输出层再在隐藏层失败。新增 tanh 模型所有参数的中心有限差分检查，
以及 sin 模型训练失败时参数和 Adam 状态不变的检查。

新增测试在旧模块上分别得到 2 项梯度失败和 4 项状态/错误行为失败。
修复后完整模块回归通过，新增 10 项断言全部通过。Adam reset 的 benchmark
smoke 输出一致性检查也通过。这一轮没有对任意用户 callable 引入自动微分，
也没有改变现有默认 swish 模型的导数和优化器算法。

## Batch AA 自适应采样与中间时刻输出

[自适应积分](adaptive.jl)按整个 CPU 批次共享的时间网格求解。原来的
`integrate_field` 和四种固定步长入口仍可直接使用。新入口可反向
积分，允许在任意一组有序时刻取样，也可使用预分配的向量场输出缓冲区。

```julia
include("diffusion/diffusion_final.jl")
using .JuliaFunDiffusion
field!(out,x,t) = copyto!(out,x)
r = adaptive_integrate_field(field!, ones(2,3); inplace=true,
    saveat=0:0.01:1, rtol=1e-8, atol=1e-10)
@assert r.time == 1 && size(r.saved) == (2,3,101)
@assert maximum(abs,r.state .- exp(1)) < 1e-8
back = adaptive_integrate_field((x,t)->x,r.state; tspan=(1,0),
    saveat=[1,.5,0], rtol=1e-8, atol=1e-10)
@assert maximum(abs,back.state .- 1) < 1e-8
@show r.accepted r.rejected r.evaluations r.max_error_ratio
```

- `field(x,t)` 接收状态矩阵和一行批次时间。允许重复使用上次返回的
  缓冲区。指定 `inplace=true` 后使用 `field!(out,x,t)`，需写满
  `out`，其余输入只读。相同输入的场值应相同，求值中不要重新抽噪声。
- 一个 Dormand–Prince 5(4) 步为所有元素估计局部误差。每项都满足
  `abs(error) ≤ atol + rtol * max(abs(old), abs(new))` 才前进。
  被拒绝的试步保留原状态，缩短步长重试。初始步长默认是区间长度的
  十分之一。`initial_step` 和 `max_step` 都以正数表示。
- 首次计算导数后，完整试步各增加六次向量场求值。成功后复用末端导数，
  重试时复用起点导数。非有限中间状态可以提前结束试步。
  `max_steps` 同时计入接受与拒绝的试步。达到预算、无法向前推进、
  初值导数非有限或插值溢出都会抛出 `FlowIntegrationError`，包含原因、
  最后接受的时间与计数。输入矩阵保持原样。
- 未指定 `on_sample` 时，`saved[:,:,i]` 与 `times[i]` 一一对应，使用四阶连续插值。请求更多
  采样点不会改变步长控制或增加向量场调用。不指定 `saveat` 时第三维为零。
- `max_error_ratio` 是已接受试步中的最大局部误差估计比值。
  最终全局误差还受舍入、问题条件数和采样覆盖影响。若已知向量场有
  很窄的变化区间，可用 `max_step` 限制步长。小于 Float32 分辨率的
  容差不能保证增加有效位数。高精度对照应同时使用 Float64 状态和向量场。

### 固定步长的修正

以 `v(t)=t` 从零积分至一，正确结果为 0.5。原先向量场返回同一个
缓冲区时，Heun 与 RK4 的后续求值会覆盖早期斜率。单步得到 1.0，
十步得到 0.55。现在对仍需使用的斜率保留副本，两个例子都得到 0.5。
大斜率求和溢出时先缩放再平均。Float16 初始状态提升到 Float32
累加并返回，避免长时间步序列在半精度下停止前进。

### 独立核查

[测试](test_adaptive.jl)用有理数核对五阶主公式、四阶嵌入公式和四阶
连续插值的所有相应阶条件，另外验证失败返回、逆向积分、批次误差控制、
多精度与中间时刻。完整模块共 668 项检查。执行以下命令可复核
[解析对照](../benchmarks/adaptive_flow.jl)。

```sh
julia --startup-file=no --project=diffusion benchmarks/adaptive_flow.jl --stress
```

一万批时变振荡方程用复指数公式独立核对。误差按每个复数状态的
`abs(预测值 − 真值) / (1 + abs(真值))` 统计最大值。
每批含 1 至 8 列，正向取 21 个采样点，反向从正向终点开始。

| Julia | 终点 | 全部采样点 | 回到起点 |
| --- | ---: | ---: | ---: |
| 1.10.12 | 7.26e-9 | 2.30e-8 | 1.31e-8 |
| 1.12.6 | 7.22e-9 | 4.38e-8 | 1.31e-8 |

下表为峰值在 0.381、宽度 0.003 的单个脉冲。积分真值由反正切函数
给出。Julia 1.12.6 的实测结果仅比较这个场景的函数调用次数与绝对误差。

| 方法 | 步数或相对容差 | 求值次数 | 终点误差 |
| --- | ---: | ---: | ---: |
| RK4 | 64 步 | 256 | 4.44e-1 |
| RK4 | 256 步 | 1,024 | 1.67e-2 |
| RK4 | 1,024 步 | 4,096 | 5.36e-9 |
| 自适应 | 1e-4 | 193 | 2.28e-4 |
| 自适应 | 1e-6 | 391 | 2.05e-6 |
| 自适应 | 1e-8 | 589 | 3.55e-8 |
| 自适应 | 1e-10 | 1,423 | 5.17e-10 |

随机初始化的条件网络另用 512 步 RK4 作参考。相对容差 1e-8 时，自适应
方法调用 67 次，终点最大绝对差约 1.94e-10。这里只测数值积分。
没有训练网络，也没有评估生成轨迹的质量。

## Batch AB 可复现的训练更新与数值失败处理

`rf_batch_sample`、`rf_eval_loss`、`rf_train_step!` 和 `rf_train!`
现在都接受 `noise` 与 `times`。噪声矩阵与训练数据同形，先乘
`sigma` 再使用。时间是 `1 × batch` 的行矩阵，每项都在 [0,1] 内。
只传其中一项时，仍会抽取另一项。两项都传入时不消耗随机数。
不指定时间时可用 `t_dist=:uniform` 或 `:logit_normal`，后者接受
`logit_mean`、`logit_std`。多轮调用中，显式传入的矩阵每轮复用。

```julia
include("diffusion/diffusion_final.jl")
using .JuliaFunDiffusion, Random
rng = MersenneTwister(51)
net = FlowVectorField(4,1;hidden_dim=8,time_emb_dim=4,n_hidden=1,rng)
opt, ema = init_adam(net), copy_flow_field(net)
x1, a, b = randn(rng,Float32,4,8), randn(rng,Float32,1,8), randn(rng,Float32,1,8)
noise = randn(rng,Float32,size(x1))
times = rf_sample_times(8;dist=:logit_normal,rng)
draws = (;noise,times,sigma=.75f0)
before = rf_eval_loss(net,x1,a,b;draws...)
saved = copy(rng)
loss = rf_train_step!(net,x1,a,b;draws...,rng,opt,ema,ema_τ=.1f0,max_grad_norm=1.)
@assert before == loss && opt.step == 1
@assert rand(rng,4) == rand(saved,4)
```

[更新实现](training_update.jl)先对所有层反向传播，再决定是否更新。
`max_grad_norm` 默认为 `nothing`。传正数时，对权重与偏置的整体
L2 范数施加一次上限，平滑项的梯度也计入，裁剪后再更新 Adam。
返回值始终是更新前的损失。单步和多轮入口均可指定 `ema`，使用
当前步的候选在线参数更新移动平均。各层参数、Adam 缓冲区和 EMA
必须有独立的可写浮点存储。

### 失败行为

- 数据、条件、模型和优化器中的无效数值，以及不匹配的形状、共用
  写入缓冲区等问题会在抽样前报错。复位优化器时允许覆盖旧的异常
  moment 值，但仍检查存储是否独立。
- 旧版遇到非有限训练数据时可能写入 NaN 权重。早期层的二阶矩异常时，
  旧版还会先更新最后一层并推进步数，再在求平方根时失败。
- 新版先在目标精度中检查所有候选值，全部通过才写回原缓冲区并推进
  步数。损失、梯度、候选权重、moment 或 EMA 发生不可表示的溢出，
  当步的模型、优化器与 EMA 保持原样。已经完成的前几步不会回滚。
  抽样后才出现的错误会消耗已抽取的随机数。可以保存显式输入进行重试。
- 大数平方会先尝试恢复可表示的均方值和加权二阶矩。偏差修正后的
  方差过大时，用更宽精度计算最终 Adam 更新。检查覆盖普通可写数组
  上的数值失败，不包含用户自定义存储在写入过程中抛出的异常。

### 验证

[新增测试](test_training_update.jl)涵盖显式抽样、整网裁剪、SGD 和 Adam、
混合精度、EMA、失败后重试和底层数组引用。Julia 1.10.12 和 1.12.6
均通过全部 180 项。1.12 完整扩散模块共 848 项。

两版 Julia 各自与修改前的实现进行八组对照。条件为 Float32 或 Float64、
SGD 或 Adam、平滑权重 0 或 0.01。每组用相同种子连续更新 100 步，
逐步比较损失、全部参数、EMA 和 Adam 状态，正常数值样本完全一致。
候选缓冲区会增加内存分配。在输入轨迹 12 维、条件各 3 维、时间嵌入
6 维、两个 32 单元隐层、批量 128 的本地 1.12 测量中，单步额外分配
约 9–56 KB，具体数值随精度和优化器变化。

## Batch AC 条件双峰分布训练

[配对实验](../examples/CONDITIONAL_FLOW_STUDY.md)用同一组初始参数和逐批
训练样本比较均匀时间与 logit-normal 时间，分量权重和位置分别受两个
条件控制。三个种子的平均绝对分位误差分别为 0.037307 和 0.056571。
均匀时间误差较低，logit-normal 的峰间样本比例更接近连续目标。
自适应积分与 256 步 RK4 的平均逐点差异低于 3.4e-9，八步 Heun
虽然平均分位误差接近，个别初值的输出却相差超过 1。

```sh
julia --startup-file=no --project=diffusion examples/conditional_flow.jl
```

## Batch AD 以最后一维为批次

`rf_interpolate` 在多维数组上沿最后一维使用每个样本的时间。
`rf_batch_sample` 和训练、评估入口可直接接收长度为 B 的向量，或
只带前导单例维度的时间数组。交给模型的时间仍为 1 × B 行矩阵。
固定步长算法移至 [shared/flow_steps.jl](../shared/flow_steps.jl)，
与实验模块共用。参见[三个模块的输入和梯度核验](../docs/FLOW_SAMPLING.md)。

## 自适应积分中的分量容差

不同量纲的特征经常需要不同的绝对误差预算。[自适应积分](adaptive.jl)的
`atol` 和 `rtol` 可以分别使用以下形状。两者按 Julia 的广播规则与
`F × B` 状态矩阵对齐。向量表示特征容差，给各个样本指定容差时用行矩阵。

| 输入 | 作用范围 |
| --- | --- |
| 标量 | 全部状态 |
| 长度 F 的向量或 F × 1 列矩阵 | 每个特征 |
| 1 × B 行矩阵 | 每个样本 |
| F × B 矩阵 | 每个分量 |

积分器在调用向量场前复制并校验容差，保留单行或单列的紧凑形状。
每个分量的两种容差都必须非负且有限，转为积分精度后至少有一种为正。
批次仍共享时间网格。任一分量的局部误差估计超过预算，整批就缩短步长重试。
`saveat` 只决定输出时刻。全局误差需要用解析解或步长加密另行核对。

```julia
include("diffusion/diffusion_final.jl")
using .JuliaFunDiffusion
x = [1e-12 -2e-12 3e-12; 1. -2. 3.]
field(y,t) = [9., 0.] .* y
opts = (; rtol=[1e-9 1e-7 1e-6], initial_step=1., saveat=0:.05:1)
for atol in (1e-7, [1e-23, 1e-7])
    r = adaptive_integrate_field(field,x; opts...,atol)
    relative = maximum(abs, r.state[1,:] ./ (exp(9) .* x[1,:]) .- 1)
    @show atol r.evaluations relative
end
```

第一行从极小初值按指数增长，第二行保持常数。在 Julia 1.12.6 上，
统一绝对容差使第一行的终点最大相对误差约为 77.5%，求值 7 次。
只收紧第一行的绝对容差后，最大相对误差约为 1.79e-9，求值 925 次。
该结果仅描述这个构造算例。[测试](test_adaptive.jl)还以四次多项式的
单步求积误差核对每个位置的容差，并检查逆向积分、原地向量场、非法输入
和等值容差矩阵与原标量结果的一致性。

## Batch AN 自适应积分的流式采样

只需要逐帧计算统计量或写文件时，可给 [积分器](adaptive.jl) 传入
`on_sample(index, time, sample)`。回调顺序与 `saveat` 一致，索引从 1
开始，重复时刻逐次送出。回调拿到的矩阵独立于积分状态，每次重复使用。
回调返回值会被忽略。长期保存或交给异步任务前需调用 `copy(sample)`。
回调抛出的异常会直接传出，积分
中途失败时已完成的回调不会撤销。

流式返回仍有完整的 `times`，`saved` 形状为 `F × B × 0`。对于 N 个
采样时刻，额外采样存储从 O(FBN) 降为 O(FB + N)，另计回调自行保存的数据。
不传回调时保留原来的完整历史。

```julia
include("diffusion/diffusion_final.jl")
using .JuliaFunDiffusion
function peak(stream)
    x = ones(32,32)
    m = Ref(-Inf)
    take(i,t,s) = (m[] = max(m[], maximum(s)))
    r = adaptive_integrate_field((y,t)->y, x; saveat=0:.0001:1,
                                 on_sample=stream ? take : nothing)
    return stream ? m[] : maximum(r.saved)
end
@assert peak(false) == peak(true)
for stream in (false,true)
    runs = [@timed peak(stream) for _ in 1:5]
    @show stream minimum(r.bytes for r in runs) minimum(r.time for r in runs)
end
```

本地以 32 × 32 个 Float64 状态、10,001 个时刻求最大值，比较预热后五次
运行的最小分配字节数和最短时间。两个模式返回相同最大值。分配量为
`@timed` 的累计值，耗时随机器和负载变化。

| Julia | 完整历史分配字节 | 流式分配字节 | 完整历史耗时 | 流式耗时 |
| --- | ---: | ---: | ---: | ---: |
| 1.10.11 | 82,347,632 | 427,792 | 97.7 ms | 48.5 ms |
| 1.12.6 | 82,218,456 | 294,496 | 46.3 ms | 24.7 ms |

## Batch AO 在已知时刻强制落步

如果已知外部输入在某个时刻开始快速变化，可以将这些时刻传给
[`adaptive_integrate_field`](adaptive.jl) 的 `tstops`。积分器会让接受步
恰好停在每个指定时刻。原来的 `saveat` 只控制采样，在已接受步内部使用
插值。如果所有求值点都错过了一个窄脉冲，即使在峰顶取样，也可能得到零。

下面的三角脉冲中心为 3/8，半宽为 1/4096，高度为半宽的倒数。
从 0 积到 1，面积恰为 1。起点、峰顶和终点把脉冲分成两条直线。
在这三处要求落步，即可让求解器看到整个脉冲。

```julia
include("diffusion/diffusion_final.jl")
using .JuliaFunDiffusion
c, w = 3/8, 1/4096
field(x,t) = max.(0., 1 .- abs.(t .- c) ./ w) ./ w
result = adaptive_integrate_field(field, zeros(1,1);
    initial_step=1., rtol=1e-9, atol=1e-11,
    tstops=(c-w, c, c+w), saveat=range(c-2w,c+2w;length=257))
@show result.evaluations only(result.state)
```

在 DSW 上用 Julia 1.12.6 运行
`julia --startup-file=no --project=diffusion benchmarks/adaptive_flow.jl --stress`，
以分段二次解析积分核对 257 个采样点。
[同一基准](../benchmarks/adaptive_flow.jl)还验证了 10,000 批时变振荡方程。

| 步长设置 | 向量场求值次数 | 终点绝对误差 | 采样最大绝对误差 |
| --- | ---: | ---: | ---: |
| 初始步长 1，只指定采样网格 | 7 | 1 | 1 |
| 全程限制最大步长为半宽 | 24,577 | 1.11e-16 | 5.85e-14 |
| 只指定三个落步时刻 | 49 | 1.11e-16 | 5.85e-14 |

此例利用已知的脉冲位置和形状。求解器不会自动定位未给出的脉冲。
指定时刻必须按积分方向排列，允许重复和区间端点。不同时间在工作精度下
无法区分时会报错。反向积分使用降序时刻。所有区间共享 `max_steps`
预算，拒绝的试步也计入。默认模式复用边界导数，要求向量场在边界连续。

## 已知切换时刻的分段向量场

速度指令在 0.5 秒从 2 跳到 −1，位置保持连续。此时用
`piecewise=true` 并把切换时刻放入 `tstops`。求解器在完全相同的时刻
分别用前一段和后一段的指令求导，不需要给时间加减微小偏移。

```julia
include("diffusion/diffusion_final.jl")
using .JuliaFunDiffusion
velocity(y,t,j) = fill((2.,-1.)[j], size(y))
opts = (;piecewise=true, tstops=(.5,), initial_step=1., rtol=1e-9, atol=1e-12)
grid = [0., .5, .5, 1.]
r = adaptive_integrate_field(velocity, zeros(1,1); opts..., saveat=grid)
back = adaptive_integrate_field(velocity, r.state; opts..., tspan=(1.,0.), saveat=reverse(grid))
@assert vec(r.saved) == reverse(vec(back.saved)) == [0., 1., 1., .5]
@assert r.evaluations == back.evaluations == 14
```

- `field(y,t,j)` 和原地形式 `field!(out,y,t,j)` 的末参数是段号。
  内部切换时刻去重后，按物理时间从早到晚从 1 编号。逆向时按降序给
  `tstops`，求解器从最后一段开始。重复时刻和区间端点不增加段号。
- 每段重新使用 `initial_step`，省略时取该段时长的十分之一，至少跨过沿积分方向的一个浮点时间间隔。
  各段共享状态、工作数组、误差容差和试步预算。耗尽预算会抛出
  `FlowIntegrationError`，其 `reason` 为 `:budget`，可检查停留时间与累计计数。
  若全程有 N 个非空段且所有试步都完成了各级求值，场求值总数为
  `N + 6*(accepted + rejected)`。
- `saveat` 和流式回调 `on_sample` 可跨段使用。切换点重复采样返回相同的连续状态。
  该模式不自动检测跳变，不支持在切换点重置状态。

在 Julia 1.12.6、单线程、`-O1` 下，上例正向接受 2 步、拒绝 0 步，
4 个采样值与解析解精确一致。手动分两次求解同样只需 14 次场求值。
把同一跳变写成 `ifelse.(t .< .5, 2., -1.)` 交给默认连续场模式则超出其适用条件，
实测拒绝 59 步，场求值 787 次，最大采样误差约 `7.34e-9`。

另以 8 × 16 的 Float64 零矩阵为初值，64 个等长段循环使用
`[1., -2., 3., -4.]`，原地填充导数，`initial_step=1.`，只保留终值。
手动逐段调用与单次分段积分均求值 448 次，终值均为 −0.5。预热后
5 次 `@timed` 的最小累计分配量分别为 720,896 和 12,880 字节。
具体分配量随 Julia 版本与编译选项变化。
