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

## 使用

```bash
julia --project=diffusion diffusion/diffusion_final_test.jl
```
