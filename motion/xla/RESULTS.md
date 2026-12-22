# G1 单卡实测

在指定的阿里云 DSW 上使用一张 NVIDIA RTX PRO 5000 72GB Blackwell。训练网络使用 Julia 1.12.6、Lux 1.31.4、Reactant 0.2.275 和 Enzyme 0.13.195。Lux 的前向与反向图嵌入 XLA 训练程序。JAX 负责组织训练，上游仿真器保留各自的物理实现。评测运行在独立进程，使用固定版本的原版评测器。InstantTrack 和 BlinkMimic 按各自的 PyTorch 评测脚本打分。

- [配置和复现命令](README.md) · [上游版本](releases.json) · [分组统计](../benchmark_results/mimic/xla/metrics.json) · [逐次结果索引](../benchmark_results/mimic/xla/index.json)
- [四副本跟踪曲线](../benchmark_results/mimic/xla/tracking.png) · [预编译对照](../benchmark_results/mimic/xla/tracking-aot.png) · [速度控制曲线](../benchmark_results/mimic/xla/velocity.png) · [∇Mimic 曲线](../benchmark_results/mimic/xla/nabla.png)

总索引收录 64 次完整训练和 2,521 个评测点，共 2,537,048 个仿真回合。已逐点[复核原始分数](../benchmark_results/mimic/xla/check-scores.json)，并核对了 InstantTrack 和 BlinkMimic 的 [746 组转换权重](../benchmark_results/mimic/xla/check-exports.json)。另有 [InstantTrack 单副本主实验](#instanttrack-30-分钟主实验)的 5 次训练、85 个评测点，单独建索引和核验。

独立评测耗时与训练分开。InstantTrack 与 BlinkMimic 的发布版计时从初始采集后、学习器编译前开始，另外保留按 XMimic 计时的预编译对照（AOT）。XMimic、XSoma 在预编译后开始计时。达标取连续通过区间的首个检查点。保存间隔会限制时间分辨率。DSW 为共享环境，CPU、GPU 负载和硬件型号都会影响耗时。跨设备结果能用相同协议比较策略质量，无法直接计算训练加速比。

## 多种子复测

在 40 段 LAFAN1 动作上，首次达标只看归一化回报 ≥ 0.82。连续达标还要求每个检查点的四份副本全部零失败。范围为各次连续三次达标时间的最小和最大值，回落按所有种子累计。表中时间取均值，只计算达到该列要求的种子。InstantTrack 和 BlinkMimic 逐一对照了各自发布版的 `time_to_target.py`。两代 XMimic 均使用种子 0–7。

| 方法 | 达标种子 | 评测点 | 首次 ≥ 0.82 (s) | 连续三次 (s) | 范围 (s) | 连续六次 (s) | 回落次数 | 末次回报 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| InstantTrack v1.4.1，含编译 | 14/15 | 437 | 176.27 | 258.01 | 196.67–312.22 | 250.02 (7/15) | 27 | 0.8589 |
| BlinkMimic，含编译 | 3/3 | 105 | 190.40 | 316.30 | 300.73–329.49 | 316.30 | 3 | 0.8613 |
| InstantTrack v1.4.1，AOT 对照 | 3/3 | 99 | 153.15 | 207.14 | 168.64–238.42 | 207.14 | 7 | 0.8611 |
| BlinkMimic，AOT 对照 | 3/3 | 105 | 141.52 | 232.26 | 191.20–277.99 | 273.82 | 8 | 0.8616 |
| XMimic v1 | 8/8 | 268 | 149.12 | 213.44 | 156.07–286.21 | 241.55 | 8 | 0.8605 |
| XMimic v2 | 8/8 | 112 | 40.94 | 47.69 | 40.63–67.88 | 45.46 (6/8) | 4 | 0.8667 |

XMimic v2 的种子 5、7 在 1.6 分钟预算内未连续通过六次，因此六次达标列的均值少了两个种子。种子 0 的末次检查点在 160 个回合中有一次失败。4 次回落均涉及 `fallAndGetUp2` 的受试者 2 或 3。按同一张卡上两组各 8 个种子的连续三次达标均值计算，v1 耗时约为 v2 的 4.48 倍。两组都使用 Lux/XLA，物理引擎、网络和训练配置不同。

另外用种子 0 独立训练了 [6.2 分钟的 XMimic v2](../benchmark_results/mimic/xla/XM2quality--xmimic2-s0.json)。52 个检查点按 25、25、2 分组，61.04 秒连续达标，之后无回落。第 5,200 轮的末次回报为 0.88557、零失败。这次训练与上表 1.6 分钟的实验分开计分。

[XMimic v1 原配置](https://github.com/nico-bohlinger/xmimic/tree/2616fce7b26d49153d042f962a7d80ee3ae11ab1) 训练时为每个世界分配 256 行约束，偶尔会跳过超额的约束行。8 次训练共记录 69 次 `nefc overflow`，独立评测使用 500 行，未见溢出。另用 [500 行训练的种子 0](../benchmark_results/mimic/xla/xm500s0.json) 单独复测，未见溢出，204.17 秒连续达标，末次回报 0.8618。该次评测曾因主机内存不足中断，之后保留原来的 31 个检查点，限制 CPU 并发后以原分组跑完 4,960 个回合。这个对照不计入 v1 默认配置。

### InstantTrack 与 BlinkMimic 的跟踪精度

**InstantTrack 细网格**按[发布版协议](https://github.com/Huy-Quang-Dao/instantTrack/tree/v1.4.1)完成了种子 0–14，每次训练 6 分钟。15 个种子首次达到 0.82 的平均时间为 2.94 分钟。14 个种子连续三次达标，用时均值 4.30 分钟，样本标准差 0.66 分钟。发布版脚本将全组连续三次达标结果记为有 1 次未达标。连续六次达标的只有 7 个种子，所以两列均值不能直接比较。15 次末次评测共 2,400 个回合，失败 13 个，8 个种子末次零失败。

[种子 13](../benchmark_results/mimic/xla/ITfineE--instanttrack-s13.json)在第 1,300 轮首次达到 0.82，下一次评测又跌破阈值。之后多次出现 `jumps1_subject2` 跳跃失败，直到第 2,796 轮结束也没有连续通过三次。种子 10、12、14 在首次连续达标后没有回落。种子 10 在第 1,300、200、1,750 轮日志后各中断一次，种子 11 在第 250 轮日志后中断一次。同期 DSW 的内存不足终止计数增加。均以原种子和参数从头训练，保留中断目录，统计只纳入各自第一份完整实验。

**为什么要检查四个副本？** 15 个种子的 437 个检查点中，238 个的平均回报达到 0.82，其中 111 个还有动作失败。若只查一个副本，可能漏掉其余副本的失败。例如，单独查看种子 13 的第 0、1 或 3 号副本，各自都能连续通过三次。第 2 号副本和四副本联合判定均未通过。这里固定选取原评测中的一个副本，沿用整百轮网格，没有重新运行单副本仿真。

| 检查点范围 | 检查点数 | 零失败 | 仅 1 个副本失败 | 2 个失败 | 3 个失败 | 4 个失败 | 失败回合数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 平均回报 ≥ 0.82 | 238 | 127 | 38 | 12 | 17 | 44 | 368 |
| 连续达标后回落 | 27 | 0 | 14 | 1 | 5 | 7 | 66 |
| 各种子的末次检查点 | 15 | 8 | 4 | 1 | 1 | 1 | 13 |

三行有重叠。同一副本可以有多个动作失败。回落的 27 个检查点中，18 个涉及 `jumps1_subject2`，该动作占 66 个失败回合中的 41 个。末次检查点仍有 6 个回合在这个动作上失败。[逐副本数据](../benchmark_results/mimic/xla/replicas.json)还包含 BlinkMimic 和两组预编译对照，共 24 次训练、746 个检查点和 119,360 个已评测回合。它们都已计入总索引。

![InstantTrack 各种子的失败副本数和连续达标起点](../benchmark_results/mimic/xla/replicas.png)

上游 RTX 5090 的 15 种子表格使用开发版本，连续三次达标均值 2.74 分钟，种子 10–14 的稳态训练速度为 11.87 轮/秒。DSW 同一批种子的稳态速度为 7.94 轮/秒。只看与上游发布版复测相同的种子 0–2，DSW 分别用 3.76、3.58 和 4.19 分钟连续三次达标，平均 3.85 分钟，上游平均 2.77 分钟。空缓存短测首次编译用了 252.23 秒。15 次正式训练在同一缓存目录独立启动，每次计入编译或缓存加载，平均用时 15.46 秒。

**BlinkMimic 正式计时**从首次采集后开始。空缓存短测编译耗时 203.43 秒。正式训练 3 个种子的编译或加载耗时均值为 18.74 秒，已包含在平均 480.02 秒的训练时间内。3 次训练每次 3,500 轮，平均每轮 137.15 毫秒。全部末次策略都零失败。连续三次达标均值为 5.27 分钟，高于[上游 RTX 4090 上的 3.38 分钟](https://github.com/fuyichen0725/blinkmimic/tree/d264658d6c9ce61fb52f9f0f8985a369f3ccc409)。种子 1 在第 2,900 和 3,300 轮分别有格斗和起身动作失败，种子 2 在第 3,200 轮有一次起身失败。

| 训练预算 | 实际选点均时 (s) | 四副本回报 | 每份失败数 / 40 |
| --- | ---: | ---: | ---: |
| 3.1 分钟 | 177.25 | 0.8171 | 1.917 |
| 4.5 分钟 | 260.22 | 0.8487 | 0 |
| 7.8 分钟 | 458.67 | 0.8604 | 0.167 |

另用各自的 `tools/eval_metrics.py`，对种子 0–2 每个策略各评测一遍 40 个动作。表中为单副本均值。BlinkMimic 正式计时组在 7.8 分钟内的最后一次保存分别是第 3,300、3,300 和 3,400 轮。AOT 对照组的末次策略取 InstantTrack 的 6 分钟实验最后一次定期保存和 BlinkMimic 第 3,500 轮。

| 方法 | 轮次 | 归一化回报 | 失败 / 40 | 身体位置 (cm) | 身体朝向 (°) | 关节角 (°) | 足底滑移 (cm/s) | 接触一致率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [BlinkMimic，含编译](../benchmark_results/mimic/xla/quality-blinkmimic-fine.json) | 2,000 | 0.8516 | 0 | 3.79 | 7.40 | 4.02 | 6.94 | 75.71% |
| BlinkMimic，含编译 | 7.8 分钟内 | 0.8593 | 0.33 | 3.48 | 6.93 | 4.16 | 6.69 | 76.33% |
| [InstantTrack，AOT](../benchmark_results/mimic/xla/quality-instanttrack.json) | 2,000 | 0.8504 | 0 | 3.82 | 7.44 | 4.06 | 7.04 | 75.60% |
| InstantTrack，AOT | 末次 | 0.8614 | 0 | 3.57 | 7.25 | 4.45 | 6.75 | 76.61% |
| [BlinkMimic，AOT](../benchmark_results/mimic/xla/quality-blinkmimic.json) | 2,000 | 0.8538 | 0.33 | 3.73 | 7.22 | 3.98 | 6.92 | 75.74% |
| BlinkMimic，AOT | 末次 | 0.8611 | 0 | 3.44 | 6.92 | 4.30 | 6.63 | 76.60% |

### InstantTrack 30 分钟主实验

[5 个种子](../benchmark_results/mimic/instant-main/index.json)全部连续三次达标，起点平均为 **239.19 秒**，样本标准差 73.53 秒。每个种子在同一起点也都连续六次达标，直到训练结束没有回落。首次三连的时间按[上游比较脚本](https://github.com/Huy-Quang-Dao/instantTrack/blob/v1.4.1/tools/compare.py)取三次评测中的第一个检查点。下表另列第三个检查点的训练时间，区分首次通过和能够确认三连通过的时刻。

| 种子 | 训练轮数 | 三连起始轮 | 起点 (s) | 第三点 (s) | 30 分钟内回报 | 末次回报 | 全程失败 / 680 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [0](../benchmark_results/mimic/instant-main/ITmain--instanttrack-s0.json) | 14,261 | 2,881 | 360.14 | 540.02 | 0.875946 | 0.876347 | 2 |
| [1](../benchmark_results/mimic/instant-main/ITmain-20261222--instanttrack-s1.json) | 14,920 | 1,535 | 180.05 | 360.02 | 0.879703 | 0.877793 | 0 |
| [2](../benchmark_results/mimic/instant-main/ITmain-20261222--instanttrack-s2.json) | 14,955 | 2,000 | 238.34 | 477.85 | 0.872368 | 0.875856 | 1 |
| [3](../benchmark_results/mimic/instant-main/ITmain-20261222--instanttrack-s3.json) | 14,649 | 1,465 | 180.06 | 360.09 | 0.876154 | 0.879159 | 0 |
| [4](../benchmark_results/mimic/instant-main/ITmain-20261222--instanttrack-s4.json) | 15,036 | 2,000 | 237.34 | 475.70 | 0.873433 | 0.878650 | 2 |

每次训练保存 17 个检查点，按 8、8、1 分组。单副本评测每个检查点的 40 段动作，共 3,400 个回合。5 次失败全部发生在首次三连的起点之前。5 份末次策略的 200 个回合全部通过。单副本主实验与上面的四副本细网格分别计分，评测频率、失败判据和训练预算均不同。

[按预算选点](../benchmark_results/mimic/instant-main/metrics.json)时，9、15、30 分钟内的最后可用检查点平均训练时间分别为 485.52、729.33 和 1,706.95 秒，平均回报为 0.863598、0.872969 和 **0.875521**。5 次训练在预算内的最后一次保存均为第 14,000 轮。训练结束时另存的策略平均回报为 **0.877561**，对应的评测时间戳超出预算 0.007–0.122 秒。两组均零失败。

2026-12-22 在 DSW 上保留了[原种子 0](../benchmark_results/mimic/instant-main-s0.json)，从头重跑之前在第 3,750 轮后中断的种子 1，并补齐种子 2–4。四次新训练使用代码快照 `7bb84ba`。除种子和输出目录外，五份训练配置相同。共享实例的内存不足终止计数从 155 增到 164，四次新训练及其评测均完整结束。此次没有运行 90 分钟协议。

[上游逐点复核](../benchmark_results/mimic/instant-main/check-scores.json)和[权重转换核验](../benchmark_results/mimic/instant-main/check-exports.json)均覆盖全部 85 个检查点。原始记录保存在 `motion/runs/lux-xla-20261216/` 下的 `ITmain/instanttrack-s0` 和 `ITmain-20261222/instanttrack-s{1..4}`。后者的上级目录还保留逐批核验结果、资源记录和重跑命令。

五份末次策略均通过单条和 512 条输入两种 [Julia 推理核验](../benchmark_results/mimic/instant-main/inference.png)。相对于上游 CPU 网络，GPU 输出的最大相对 L2 误差分别为 0.000167 和 0.000831，均低于 0.005。同步 GPU 推理耗时中位数分别为 0.132 和 0.401 毫秒，仅计策略前向计算。

![InstantTrack 主实验的五条训练曲线和逐种子达标时间](../benchmark_results/mimic/instant-main/instant-main.png)

### ∇Mimic（NablaMimic）

[种子 0](../benchmark_results/mimic/xla/nb01.json)、[种子 1](../benchmark_results/mimic/xla/Nabla--nablamimic-s1.json) 和[种子 2](../benchmark_results/mimic/xla/Nabla--nablamimic-s2.json) 均完成 24,000 次更新，每个种子评测 57 个检查点。三次末次回报均值 **0.93654**，样本标准差 0.00097，末次共 120 段动作全部零失败。首次零失败平均用时 3.19 分钟。从最后一次失败之后第一个零失败检查点计，平均用时 8.13 分钟。零失败时间只使用实际观测。

| 回报阈值 | 达到的种子 | 首个实测点 (min) | 相邻点插值 (min) | 插值更新数 |
| --- | ---: | ---: | ---: | ---: |
| 0.721 | 3/3 | 2.75 | 1.59 | 292 |
| 0.866 | 3/3 | 5.44 | 5.17 | 951 |
| 0.890 | 3/3 | 11.72 | 10.81 | 1,996 |
| 0.938 | 1/3 | 108.87 | 106.93 | 19,641 |

0.938 一档只有种子 0 达到。这里使用 [v0.3.1 的默认 LAFAN1 配置](https://github.com/sailab-ai/NablaMimic/tree/v0.3.1)，包括连续窗口、刚体原点速度和平均策略。与[上游实验](https://sailab.ai/nablamimic/)使用的 RTX PRO 6000 型号不同。

对[上游论文版五个种子的参考曲线](https://github.com/sailab-ai/NablaMimic/blob/v0.3.1/docs/results/reference/nablamimic_arxiv_v2_lafan1.json)按相邻评测点线性插值，[本仓库的复算](../benchmark_results/mimic/xla/check-nabla-reference.json)与[上游表格](https://github.com/sailab-ai/NablaMimic/blob/v0.3.1/docs/results/lafan1_v2/README.md)中五档阈值的更新数范围全部吻合。分钟数均值有差异，例如 0.866 这一档用曲线中的小时列算得 5.30 分钟，表格为 5.9 分钟。DSW 的实测保留原始时钟，未按硬件性能换算。

### XSoma 速度跟踪

在混合地形上，每个检查点独立评测 2,048 个 20 秒回合。线速度奖励 ≥ 0.95 且角速度奖励 ≥ 0.80 连续三次才达标。下表的 15 分钟指标用[原版表格脚本](https://github.com/nico-bohlinger/xsoma/blob/f05c91249b1ea7e78cc7684254465701449941df/tools/make_figures.py)在训练预算以内选点。两代都没有达标后回落。v2 训练采用 NablaEngine，评测和 v1 一样采用 MuJoCo Warp。

| 15 分钟实验 | 达标种子 | 评测点 | 首次连续达标 (s) | 线速度误差 (m/s) | 偏航角速度误差 (rad/s) | 无摔倒率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XSoma v1 | 5/5 | 291 | 146.18 | 0.3316 | 0.1052 | 99.54% |
| XSoma v2 | 4/4 | 232 | 15.41 | 0.2869 | 0.1004 | 99.58% |

每次保存至少间隔 15 秒，包含最后一次结束保存。v2 在第一个保存点已达到目标，表中 15.41 秒仅是上界。训练略过预算后，末次平均线速度误差和无摔倒率分别为 v1 的 0.3314 m/s、99.60%，v2 的 0.2844 m/s、99.66%。这两组分别有 4 和 0 条训练阶段、7 和 9 条评测阶段的求解器达到 100 次迭代上限提示。保留了原版参数和所有回合，提示条数无法换算为受影响的机器人数量。

另按[上游的细网格比较](https://github.com/nico-bohlinger/xsoma/tree/f05c91249b1ea7e78cc7684254465701449941df)每 25 轮保存一次。严格计时将首次运行的开销计入训练时间。预热版先初始化库并用临时状态运行 20 轮，之后从原始种子重新开始。

| 细网格实验 | 达标种子 | 评测点 | 连续达标 (s) | 范围 (s) | 达标环境步数 | 后续回落 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1，同间隔，3.2 分钟 | 2/2 | 111 | 141.14 | 139.45–142.84 | 4,431,872 | 0 |
| v2，严格计时，36 秒 | 4/4 | 237 | 3.540 | 3.098–4.578 | 339,968 | 0 |
| v2，预热后计时，36 秒 | 4/4 | 270 | 3.001 | 2.968–3.028 | 339,968 | 0 |

同一张卡、同样的保存间隔下，v1 的平均达标耗时为 v2 严格计时的 **39.88 倍**。两代都使用 Lux/XLA，训练物理和算法不同。v2 严格计时的种子 0 耗时最长，四个种子都在第 150 轮达标。预热版将初始化和预热耗时加回后平均为 4.075 秒。三组细网格评测分别有 4、4、6 条求解器迭代上限提示。两代共 19 次独立训练，1,141 个检查点和 2,336,768 个评测回合。用上游脚本重算的达标时间和步数全部吻合。

## 种子 0 的训练和独立评测

以下列出每个方法的首轮结果，InstantTrack 和 BlinkMimic 此处为 AOT 对照。四副本跟踪在 40 段 LAFAN1 动作上执行，每个检查点 160 个回合。首次看归一化回报 ≥ 0.82，连续三次还要求每次 160 个回合均无失败。回落计数指首次连续达标后未通过的检查点数。末次失败数为四份中每份失败的片段数取均值。

| 方法 | 评测点 | 首次 ≥ 0.82 (s) | 连续三次 (s) | 回落次数 | 末次回报 | 末次失败 / 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [InstantTrack v1.4.1](../benchmark_results/mimic/xla/it01.json) | 33 | 168.94 | 214.37 | 3 | 0.8613 | 0 |
| [BlinkMimic](../benchmark_results/mimic/xla/bl01.json) | 35 | 128.69 | 277.99 | 2 | 0.8629 | 0 |
| [XMimic v1](../benchmark_results/mimic/xla/xm01.json) | 33 | 158.33 | 206.92 | 0 | 0.8632 | 0 |
| [XMimic v2](../benchmark_results/mimic/xla/xm2s0.json) | 14 | 40.63 | 40.63 | 2 | 0.8654 | 0.25 |

速度跟踪在混合地形上每个检查点评测 2,048 个机器人。线速度奖励 ≥ 0.95、角速度奖励 ≥ 0.8 连续三次，v2 还要求之后不回落。

| 方法 | 预算 | 评测点 | 达标 (s) | 末次线速度误差 (m/s) | 末次无摔倒率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [XSoma v1](../benchmark_results/mimic/xla/xs01.json) | 15 分钟 | 53 | 168.26 | 0.3342 | 99.85% |
| [XSoma v2 细网格](../benchmark_results/mimic/xla/xs2f01.json) | 36 秒 | 68 | 2.97 | 0.2755 | 99.61% |

这两次速度跟踪实验在首次达标后均无回落。v2 细网格每 25 轮保存，按 best1 默认预热后计时，若加上初始化和 20 轮预热开销约为 3.73 秒。

[∇Mimic](../benchmark_results/mimic/xla/nb01.json) 也可以用 `deltamimic` 启动。24,000 次更新共按 `plan_v1` 评测 57 个检查点，每个检查点跑 40 个完整动作各一次。第 750 次更新首次零失败，用时 243.60 秒。第 1,500 次更新有一次失败，此后均为零失败。第 20,000 次更新达到峰值 0.93877，末次为 0.93724。

## Lux 图和部署策略核验

在相同参数和输入上对照上游实现，22 组网络的前向输出相对 L2 误差均为零。VJP 的最大相对 L2 误差为 [v1](../benchmark_results/mimic/xla/check-v1.json) 0.003682、[v2](../benchmark_results/mimic/xla/check-v2.json) 0.000629、[∇Mimic](../benchmark_results/mimic/xla/check-nabla.json) 0，均低于 0.005。另校验了延迟更新。

对总索引里的 64 份末次策略，用 [Julia 部署入口](policy.jl) 在 DSW 上分别编译单条输入和批量 512 的策略。对照动作由上游 CPU 网络生成。两种批量共 128 项核验全部通过，GPU 相对 L2 误差最大为 0.002672，低于上限 0.005。核验的输入包含检查点样例和固定随机数据，正式回报仍以模拟器评测为准。

下表和[耗时图](../benchmark_results/mimic/xla/inference.png)使用同一份 Julia 策略及输入。单线程 BLAS 测 15 次，GPU 编译和预热后同步测 100 次。先求每个策略每次调用的中位耗时，再跨策略取中位数。时间单位为毫秒，仅计策略计算，排除编译、传输、仿真和训练。最后一列为逐策略 CPU 耗时除以 GPU 耗时后取中位数。

| 策略 | 数量 | 单条 GPU | 单条 CPU | 512 条 GPU | 512 条 CPU | 512 条 CPU / GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| InstantTrack | 18 | 0.109 | 2.069 | 0.406 | 72.42 | 177.9 |
| BlinkMimic | 6 | 0.130 | 2.059 | 0.411 | 73.29 | 179.0 |
| XMimic v1 | 9 | 0.107 | 2.065 | 0.407 | 71.74 | 176.2 |
| XMimic v2 | 9 | 0.096 | 1.101 | 0.323 | 51.75 | 161.0 |
| XSoma v1 | 7 | 0.056 | 0.019 | 0.086 | 7.79 | 89.2 |
| XSoma v2 | 12 | 0.052 | 0.018 | 0.088 | 7.67 | 86.8 |
| ∇Mimic | 3 | 0.134 | 2.036 | 0.443 | 87.81 | 198.5 |

对每次只输入一条观测的 XSoma，单线程 CPU 更快。七套配置在批量 512 时均由 GPU 更快完成。这里的倍数仅适用于这些批量和硬件下的策略前向计算。

## 复核

从仓库的 `motion/` 运行。下列离线核验读取结果索引、验证各次实验记录的 SHA-256、重新计算达标时间和分组统计。原始训练日志、评测文件与权重保留在 DSW 的 `/jfs/application/user/bgl/ReproduceEverything/motion/runs/lux-xla-20261216/`。每次实验的 JSON 中，`directory` 是相对于该目录的路径。早期实验的部分运行库明细只在控制台日志中留存。

```sh
python3 xla/study.py --verify benchmark_results/mimic/xla --require-inference
python3 xla/quality.py --verify benchmark_results/mimic/xla
python3 xla/check_scores.py --verify benchmark_results/mimic/xla
python3 xla/replicas.py benchmark_results/mimic/xla --verify benchmark_results/mimic/xla/replicas.json
python3 xla/study.py --verify benchmark_results/mimic/instant-main --require-inference
python3 xla/check_scores.py --verify benchmark_results/mimic/instant-main
python3 -m unittest discover -s xla -p 'test_*.py'
```
