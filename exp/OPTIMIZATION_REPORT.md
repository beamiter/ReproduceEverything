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

## Batch J 的 GAE 目标修正

现役 `generalized_advantages` 原先在终止状态和零折扣时仍计算
`0 * next_value`。未使用的 bootstrap 为 NaN 或 Inf 时会污染优势与回报，
终止前的有效转移也会受到影响。NaN、正负 Inf 与两种屏蔽条件的十二条
回归断言在旧实现全部失败。现在先判断是否使用 bootstrap，再读取它。

GAE 还会将下一个 episode 的非有限 trace 乘以零，或在 padding 位置把
零优势加回无效 value，生成 NaN return。现在终止边界和零 trace 系数直接
结束递归，无效位置的优势及回报均为零。旧版 padding 回报断言同样先失败。

新增可选 `truncated` 标记，时间限制结束保留输入的 next-state value，
并在后向 trace 中隔断下一个 episode。标记形状必须匹配输入，三个标记
数组只接受布尔值或 0/1。调用方应提供截断前最终观测的 value。
向量与时间×batch 矩阵测试覆盖终止、截断、零折扣、零 lambda、padding
以及归一化后的回报。

CPU 完整模块测试的原 151 条断言继续通过，新增 26 条。测试不覆盖完整
训练或 GPU，GAE 继续采用原有 Float32 输出约定。

### GAE 默认归一化及回报精度

后续数值复核发现，Float32 的 ±1e30 优势在方差平方时溢出，归一化把
有效信号全部变为零；常数组也可能因均值舍入产生非零优势。Float64 的
相反极值可在减均值时溢出。现归一化先减一个有效参考点，再按最大差值
缩放，必要时先将相反极值减半，最后对中心差值再次缩放后计算方差。
常数组直接得到精确零，偏移附近相邻浮点值的差异也保留。权重继续用于
加权均值及方差，并在输出阶段按原约定再次相乘。零权重的 NaN/Inf 继续忽略，
权重仍须有限、非负且原精度下总和有限为正。输出保留原浮点精度。

GAE 先以 Float64 累计优势，并在归一化后转换为原有 Float32 输出，
避免可归一化的有效优势过早溢出。回报直接构建为 reward 加 bootstrap 和
trace，不再通过先减 critic value 再加回它重建。例如 terminal reward=1、
value=1e30 时原回报为零，现回报严格为 Float32(1)。

六个定向回归在修复前五失败、一通过，修复后全部通过。新增二十五条数值
断言覆盖常数、极端正负值、相邻大数、微小数、权重、padding 和输出类型。
再补四条断言，验证全填充批次的优势和回报均为零，以及 Float64 输入差异在
归一化前得到保留。完整 exp CPU 模块测试共 206 条断言全部通过。有限精度仍限制可表达的极小
相对权重及差值，未执行完整训练或 GPU 验证。

## Batch V 填充位置和跨模块复核

`exp` 与 `rl` 共用 [GAE](../shared/returns.jl)、[策略目标的标量计算](../shared/policy_terms.jl)
和 [C51 投影](../shared/categorical_projection.jl)。两个模块保留各自的调用方式。
实验接口的 PPO 仍使用 one-hot 动作和显式掩码，C51 仍接收逐样本的
`bootstrap_discounts`。实验 GAE 允许 `normalize=false` 时观察原始无效回合，
已终止或截断的前一回合不会接入后续回报。无效时间步可用 `valid=false` 显式隔离。

PPO 和 GRPO 在非线性计算前屏蔽填充位置。旧版带 NaN 的填充列可能在前向得到
有限损失，反向却出现 NaN。现在有效动作列必须归一化，未参与损失的填充列可以
含 NaN。负无穷可用于排除未选动作。C51 的未使用后继分布无需含占位概率。

[交叉复测](../benchmarks/rollout_consistency.jl)在 Julia 1.12.6 上通过了
4,000 组 GAE、2,000 批 C51 及 50 批策略梯度对照。GAE 的 Float32 输出
与 256 位参考递推一致。策略梯度最大绝对差不超过 5.56e-17，填充位梯度为零。
这是 CPU 合成数据测试，未测 GPU 或跨设备训练。

## Batch AD 流匹配时间与积分步长

`flow_matching_pair` 现在将时间向量沿最后一维对齐，支持显式噪声和
抽样重放。原先用 `[0, 0.5, 1]` 给一行三个样本指定时间，插值后会
得到三行。特征数与样本数相等时形状不会报错，时间却会按特征分配。
完整阶数的逐特征时间网格仍可使用。

`integrate_flow` 与扩散模块共用固定步长算法。向量场仍接收标量时间，
并可复用输出缓冲区。时间坐标按步号直接除以总步数，末端取 1。
Float16 初始状态改用 Float32 累加。[跨模块说明](../docs/FLOW_SAMPLING.md)
列出了支持的布局、重放示例和梯度对照。
