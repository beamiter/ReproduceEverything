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

## 使用

```bash
julia --project=diffusion diffusion/diffusion_final_test.jl
```
