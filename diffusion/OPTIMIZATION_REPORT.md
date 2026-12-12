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
