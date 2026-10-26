# EXP 全量代码分析与优化

## 总结

`exp` 原有 10 个 Pluto 实验，共约 2 万行，覆盖 CIFAR-10 分类、VAE、DDIM、Flow Matching、PPO、GRPO、Rainbow 和 Qwen3 推理。其中 7 个 notebook 内嵌完整 Manifest，同类实验重复维护训练、调度、数值函数和设备逻辑。

本次采用两层结构：

1. `exp_final.jl` 提供无导入副作用、可在 CPU 测试、与 Reactant 解耦的统一算法核心。
2. 原 Pluto notebook 继续保留交互用途，同时修正会导致错误结果、跨 episode 污染、导入即训练或本机路径加载的问题。

Reactant/XLA 仍由原 notebook 按运行环境启用，不作为核心模块的硬依赖。这样没有 GPU 的 CI 也能验证模型结构和算法公式。

## 关键问题与修复

| 范围 | 原实现问题 | 优化结果 |
| --- | --- | --- |
| 通用执行 | 多个 notebook 在 `include`/导入时立即训练；PPO/GRPO 还会修改全局 Pkg 环境 | 所有长训练改为脚本入口保护；环境由 `--project` 显式选择；Round 53：Rainbow 去掉 `Pkg.activate`/`Pkg.add` |
| 分类训练 | CNN/ResNet 使用 Conv→激活→BN；训练函数最终返回 `printf` 的结果；scheduler 多偏移一个 batch | 统一 Conv→BN→激活；返回完整 `TrainState`；修正调度进度并检查所有非有限 loss；Round 48：`warmup_cosine_schedule`；Round 53：`top_k_accuracy`；Round 83：`mean_reciprocal_rank`；Round 96：`ndcg_at_k`；Round 105：`map_at_k` |
| ResNet20 | 下采样 shortcut 使用 3×3 Conv 且没有 BN | 改为标准 1×1 projection + BN；残差分支采用无 bias Conv + BN |
| ConvMixer | 重复分类基础设施，激活与标准 ConvMixer 不一致 | 统一模型构造，使用 GELU、depthwise residual 和 pointwise mixing |
| ConvVAE | reconstruction/KL 都按整个 batch 求和，loss 随 batch size 线性变化；输入尺寸约束未检查 | 改为逐样本求和后取 batch 均值；检查 8 倍下采样和通道配置；稳定 log-variance |
| DDIM | `reverse!(channels)` 会修改调用方配置；硬编码本机 checkpoint 在导入时加载；保存目录未创建 | 复制配置后反转；移除自动本机路径加载；自动创建输出目录；验证 schedule、embedding 和步数 |
| Flow Matching | `if true || ...` 导致任何导入都会启动训练；同样会修改 `channels`；仅 Euler 采样 | 修复入口条件和配置复制；统一核心增加误差更低的 Heun 积分，同时保留 Euler 选项；Round 60：`:midpoint` RK2；Round 89：`:rk4` |
| PPO | loss 内的 `@show` 进入编译路径；rollout log-softmax 不稳定；max-step 截断被当作 terminal，critic 不 bootstrap | 移除调试输出；统一稳定 log-softmax；区分 termination/truncation，并为截断状态计算 bootstrap value |
| GRPO | 所谓 KL 为 `old_logp-new_logp`，可能为负；rollout softmax 不稳定 | 使用非负的 Schulman KL estimator；统一稳定 log-softmax；核心 API 单独接收 reference policy log-probability |
| Rainbow PER | `max_priority` 已指数化后再次做 `^alpha`；N-step 暂存为 `Any` | 最大优先级始终保存 raw priority，只在树中指数化；暂存 transition 类型稳定 |
| Rainbow episode 边界 | truncation 不清空 N-step 队列，可能把两个 episode 拼接；短尾仍使用固定 `γ^n` | termination/truncation 都 flush 队列；每条样本记录实际步数，C51 使用逐样本折扣 |
| Rainbow 性能 | 训练循环固定频率强制完整 GC | 移除手工 GC；由 Julia/设备运行时管理回收，避免周期性停顿 |
| Qwen3 padding | `size(x,1) + v !== nothing` 存在运算优先级错误；过长 prompt 缺少明确错误 | 改为显式布尔增量；padding 和 context 在编译前验证 |
| Qwen3 tokenizer | 特殊 token 分割混用字符长度与 UTF-8 字节 offset | 使用 `prevind` 和 `ncodeunits`，保证中文等多字节文本索引合法 |
| Qwen3 推理 | 每个 token 重算完整上下文，且只有 greedy 路径 | 核心新增 RoPE、固定容量 KV cache、temperature/top-k/top-p 采样原语；Round 69：`SamplingConfig.min_p`；可用于后续接入 Reactant 解码循环 |

## 统一实现映射

| 原实验 | `exp_final.jl` 对应实现 |
| --- | --- |
| `cnn.jl` | `SimpleCNN`, classification metrics, schedules |
| `conv_mixer.jl` | `ConvMixer` |
| `resnet20.jl` | `ResNet20`、标准 residual projection |
| `conv_vae.jl` | `vae_objective`, `reparameterize` |
| `ddim.jl` | `sinusoidal_embedding`, `diffusion_rates`, `ddim_denoise`, `ddim_step` |
| `flow_matching.jl` | `flow_matching_pair`, `integrate_flow`（Euler/Heun/Midpoint） |
| `ppo.jl` | `generalized_advantages`, `normalize_masked`, `ppo_objective` |
| `grpo.jl` | `group_advantages`, `grpo_objective` |
| `rainbow.jl` | `SumTree`, `PrioritizedNStepReplay`, `c51_projection`, `rainbow_objective` |
| `qwen3.jl` | `Qwen3Spec`, padding、RoPE、`KVCache`、可配置 token sampling |

## 验证

在 `exp` 目录运行：

```bash
julia --project=. exp_final_test.jl
```

测试覆盖：

- SimpleCNN、ConvMixer、ResNet20 的 Lux setup 与 CPU forward；
- 分类损失、学习率 schedule、VAE、DDIM、Flow Matching；
- GAE、PPO、GRPO 的 mask、零方差和 KL；
- 类型稳定 PER、truncation flush、逐样本 N-step、C51 概率质量；
- Qwen padding、RoPE 范数保持、KV cache 和采样过滤；
- 非法配置与越界输入快速失败。

硬件相关的 Reactant 编译、完整数据集训练和 Qwen 权重下载未在单元测试中触发；这些属于显式集成/性能测试，不应发生在模块导入阶段。

## Batch H — 采样与 C51 数值正确性

| 范围 | 原实现问题 | 修复 |
| --- | --- | --- |
| C51 support 检查 | Float32 存储的均匀 support 用固定 `atol=1e-6` 比较相邻间距，`range(-20, 20; length=51)`、`±30` 等常见 support 被误判为非均匀而抛错（vmax=1…300、11/21/51/101 atoms 中 977/1200 被拒）；`[-Inf, 0, Inf]` 通过检查后以 `InexactError` 崩溃 | 容差按最大幅值的 Float32 ulp 放宽，间距改用端到端 `(max-min)/(atoms-1)`（相对 BigFloat 参考的最大误差 9.9e-5 → 8.8e-6），非有限 support 明确报 `ArgumentError` |
| SumTree 采样 | 父节点和经 Float32 舍入，`mass - left` 可能达到右子树和并走进未初始化的零优先级叶子，`sample_replay` 抛 `sampled an uninitialized replay leaf` | 右转时把剩余质量截断到 `prevfloat(right)`，保证落在正优先级叶子 |
| `sample_categorical` | 零随机数可选中首个零权重类别；有限大权重求和溢出时总选同一类别，整数权重求和溢出时误报 "no positive probability" | 与 RL 采样器一致：按最大权重缩放、严格比较、回退到最后一个正权重 |
