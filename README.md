# ReproduceEverything

这个 Julia 实验库覆盖车辆运动、轨迹规划、机器人运动学、生成模型和强化学习。轻量数值包沿用 `JuliaFun` 这个名字。各模块有独立环境，可按实验选择依赖。

## 从一个离线实验开始

使用官方 Julia 1.12.6，在仓库根目录运行下面的命令，随后用浏览器打开新生成的 `drive.html`。无需安装第三方包。

```sh
julia --startup-file=no --project=core examples/drive_lab.jl drive.html
```

[车辆轨迹实验室](examples/DRIVE_LAB.md)把纵向规划、自行车模型和自适应积分放在同一条 40 m 路线上。可在三种弯道里比较五档积分步长和六档转向偏差，拖动时间轴并导出 CSV。

前轮持续向左偏 1°，只允许改一秒的指令，哪一秒最有效？切换到「单段纠偏」，比较八个时段。连续转弯时，在 1–2 秒额外向右修正 5.73°，终点误差从 4.928 m 降至 0.230 m。切换到发卡弯，同样偏差下效果最好的时段变成了 3–4 秒。[计算方法和适用范围](examples/DRIVE_LAB.md#只能修正一秒时哪一秒更有效)

如果出发 2 秒后才发现左偏 1°，即使把转角校准，之前积累的位置和航向误差也会让车继续偏离路线。「延迟纠偏」用[沿途位置梯度](core/README.md#同时考虑沿途误差)逐秒调整剩余转角。连续转弯时，全程位置均方根误差从只校准的 0.820 m 降至 0.080 m，降幅为 90.2%。[对比四个发现时刻](examples/DRIVE_LAB.md#发现偏差后如何回到原路线)

回到路线时，车头是否也朝着正确方向？在「延迟纠偏」下点击「载入航向偏差示例」，比较三种目标。绕行变道、持续右偏 1°、第 4 秒才发现时，从「只看位置」切换到「兼顾航向」，终点航向误差从 13.87° 降至 1.74°，全程位置均方根误差增加约 2.9 cm。[三档权重与 72 组对照](examples/DRIVE_LAB.md#用多少位置误差换取更准的朝向)

保持「兼顾航向」，选择「每次最多 3°」。相邻两秒的转角修正量最多相差 3°，首次修正从零算起。这个例子里，最大变化从 7.53° 降至 3.00°，终点航向误差升至 5.81°。展开[场景比较表](examples/DRIVE_LAB.md#每次最多改变三度会怎样)，可按误差增幅排序、回放任一组，或一次导出 432 个方案的指标。

试着改一个指令。在同一场景点击「手动调节」，将第一段修正从 +3° 调到 +2°。终点航向误差降至 2.61°，位置均方根误差却从 1.077 m 升至 1.233 m。可以[导入示例 CSV](evidence/drive-lab/manual.csv)继续调节，也可以让 [Julia 逐帧复算](examples/DRIVE_LAB.md#手动调节和回放)并与自动方案对照。

```sh
julia --startup-file=no --project=core examples/replay_drive.jl evidence/drive-lab/manual.csv
```

只能再改一秒时，展开「只改一秒，哪一段最有效？」。页面会[固定其余七段逐一试算](examples/DRIVE_LAB.md#只改一秒能否改善手动方案)，在采用建议前列出位置和航向的变化。也可直接运行下面的命令导出建议表。

```sh
julia --startup-file=no --project=core examples/replay_drive.jl --suggest evidence/drive-lab/manual.csv
```

要复核多份轨迹，可把 `--suggest` 输出重定向到 CSV，再用[离线建议对照页](docs/drive_suggestions.html)筛出「位置改善、航向误差增大」等情形。[批量操作说明](examples/DRIVE_LAB.md#批量筛选位置和航向的取舍)

想知道应该调整几次？重新载入航向偏差示例，点「手动调节」和「只校准」，展开[连续试算](examples/DRIVE_LAB.md#连续试算与停止条件)。第 2 步的终点航向误差为 0.26°，第 8 步的位置误差更小，航向误差却回到 1.82°。可任选一步采用并一次撤销。命令行用 `--improve 8` 导出每一步，建议对照页也可打开这份记录。

[![绕行变道中对照手动与自动方案。紫色轨迹表示手动方案，琥珀色虚线表示自动方案](examples/drive_edit.png)](examples/DRIVE_LAB.md#手动调节和回放)

| 想复现的内容 | 入口 |
| --- | --- |
| 几何与车辆运动 | [轻量 API 和多段车辆推演](core/README.md) · [带约束的轨迹优化](bicycle/OPTIMIZATION_REPORT.md) |
| 运动规划 | [多轴轨迹、连续时间统计](traj/OPTIMIZATION_REPORT.md) · [A*](astar/OPTIMIZATION_REPORT.md) · [接触检测实验](examples/MOTION_LAB.md) |
| 流匹配和数值积分 | [自适应容差与训练](diffusion/OPTIMIZATION_REPORT.md) · [跨模块采样](docs/FLOW_SAMPLING.md) |
| 强化学习 | [算法索引](rl/RL_ALGORITHMS_SUMMARY.md) · [多进程 R2D2](examples/RL_R2D2.md) · [延迟奖励](examples/RL_DELAYED_CHOICE.md) · [序列决策与任务适应](examples/RL_ADAPTATION.md) · [离线评估与策略改进](examples/RL_BATCH.md) · [模型规划与自我对弈](examples/RL_PLANNING.md) · [回报估计与多智能体策略](examples/RL_RETURNS.md) · [多智能体与模仿学习](examples/RL_TEAMS.md) · [连续控制与离线学习](examples/RL_CONTROL.md) · [策略优化、风险与探索](examples/RL_EXPLORATION.md) |
| 序列建模与实验 | [Transformer](dl/OPTIMIZATION_REPORT.md) · [实验模块](exp/OPTIMIZATION_REPORT.md) |
| 车辆视觉闭环 | [E2E](e2e/OPTIMIZATION_REPORT.md) · [CARLA 交付说明](docs/CARLA_BASELINE_DELIVERY.md) |
| 机器人与流体仿真 | [G1 运控](motion/README.md) · [并联踝](ankle/) · [WaterLily](waterlily/) · [DesktopVisual](desktop_visual/) |
| 复核和查阅 | [离线回归](docs/OFFLINE_REGRESSION.md) · [Pluto 索引](docs/NOTEBOOKS.md) · [升级记录](UPGRADE_ROUNDS.md) |

## 同一个算例，换一种计算方法

| 想核对的问题 | 可复现的对照 |
| --- | --- |
| 每秒采一次，两次交会都可能漏掉吗？ | [轨迹实验室](examples/MOTION_LAB.md#同样每秒测一次什么时候开始)里从零开始能检出两次，推迟半秒会全部漏掉。[接触时段的并集](traj/OPTIMIZATION_REPORT.md#接触时长与周期采样覆盖率)给出随机起点的检出概率 26.79%。 |
| 速度在指定时刻跳变，积分端点用哪个值？ | [分段向量场](diffusion/OPTIMIZATION_REPORT.md#已知切换时刻的分段向量场)按物理时间编号，切换点两侧分别求导。可反向积分，切换时刻也可以重复采样。 |
| A* 能少扩展多少个节点？ | [纵向规划](astar/OPTIMIZATION_REPORT.md#位置区间重叠时的最小行驶距离)在五个固定场景里从 4,553 降至 2,428，最优代价与一致代价搜索相同。 |
| 只从 32 个词元中抽样，需要为整张词表排序吗？ | [Transformer 采样](dl/OPTIMIZATION_REPORT.md#sampling-with-a-large-vocabulary)保留少量候选后再做概率筛选。16,384 词的单层模型中，四个输入各生成八步，缓存解码累计分配从 63.88 MB 降至 4.75 MB。 |

## 机器人策略复现

在仓库根目录运行 `python3 examples/policy_audit.py`，只用 Python 标准库就能复核四个项目的归档结果。加 `--json` 可导出指标。脚本分别统计灵巧手曾经到达与最终保持目标的次数、PushT 逐回合分数、双臂交接与末段稳握，以及两组双足测试中的跌倒次数和步速。[策略回归说明](docs/OFFLINE_REGRESSION.md#机器人策略回归)列出了数据来源和重跑命令。

[TDMPC2.jl](tdmpc2/README.md) 已加入[无官方权重、无仿真前瞻的双足从零训练](tdmpc2/SCRATCH.md)。CMA-ES 起身搭配残差 PPO 或自训数据迁移出的 TD-MPC2 策略，两者各在 120 个测试初态上走稳。还提供[紧凑 TD-MPC2 训练和前瞻对照](tdmpc2/TRAINING.md)、14 个官方模型的 Julia 推理和 12 个 DMControl 任务的[逐回合回报](tdmpc2/results/returns.csv)。

[Walker 初态对照](tdmpc2/SCRATCH.md#走得更快得分就更高吗)把两种策略的原任务得分、起身后净速和末 5 秒净速放在一起。120 对初态中，残差 PPO 的两项净速都更高，但有 6 对的原任务得分更低。用 `python3 examples/policy_audit.py --walker-pairs --json > walker.json` 导出，在[离线页](docs/walker_viewer.html)选择文件，逐个查看这些初态。

[![双足跑动、猎豹跑动、机械臂到达和双连杆摆起](tdmpc2/results/preview.png)](tdmpc2/README.md)

[BimanualACT.jl](act/README.md) 用 Julia [从零训练双臂交接策略](act/TRAINING.md)。紧凑 ACT 在 100 个标准初态下全部完成交接并由左手稳握。[抓取前方块移动 3 厘米](act/RECOVERY.md)时，同一套权重只看首帧有 11/50 次达标，重新观察后有 50/50 次达标。项目还提供原尺寸 ACT 的训练、独立权重导出和闭环评测。

紧凑 ACT 的交接能力有多少来自读出层？在[五个训练阶段](act/TRAINING.md#逐个检查点对照)对照 20 个相同初态，固定随机特征、只用 196 条示范拟合读出层也达到了 20/20 末段独持。该层占模型参数的 95.8%。[原尺寸 ACT](act/GRADIENTS.md)另用三组固定输入对照 PyTorch，每组检查 51,613,582 个梯度分量。

[减少示范后再比较](act/DEMO_COVERAGE.md)，16 条示范下，固定随机特征后拟合读出层有 9/16 次末段独持，先训练 120 次再拟合有 14/16 次。原尺寸模型另做[两次检查点、五种读出方式的闭环对照](act/READOUTS.md)，区分验证误差、实际执行偏差和左手保持。

[![方块移动后两种控制方式的实测回放](act/results/recovery/preview.png)](act/RECOVERY.md)

如果在第 270 步就停止观察，只看首帧的策略有 11 个回合得过 4 分，重新观察的策略还没有。再过一步，重新观察的 50 个回合全部得 4 分。到第 287 步，才全部满足连续 10 步左手独持。[离线对照页](docs/act_recovery.html)可打开[物理回放事件](act/test/recovery_events.json)，按初态、位移方向和截止步复核。[判据与复跑命令](act/RECOVERY.md#得过-4-分方块就交稳了吗)

[PushT.jl](pusht/README.md) 在 Julia 中直接加载 Diffusion Policy 的官方 Transformer 权重，用两帧关键点预测推杆动作。可离线查看 100 步去噪、50 个测试初态的闭环回放和 206 段演示的物理复核结果。

用 [PushT 逐种子对照](pusht/README.md#逐种子对照与覆盖率复算)复算 Julia 轨迹中 13,420 步的覆盖率，再与 Python 的回合摘要配对。双方均有 14 回合达标。打开[离线查看器](docs/pusht_viewer.html)定位最大分差或查看某一步距离达标还有多远。

[PushT 连续保持分析](pusht/README.md#首次触及与连续保持)可以指定覆盖率和连续步数。50 条 Julia 轨迹中，覆盖率曾超过 90% 的有 36 条，连续 10 步超过 90% 的有 18 条，记录最后 10 步都超过 90% 的有 6 条。14 条提前终止的轨迹没有后续观测。

[![Push-T 扩散策略闭环回放](pusht/results/preview.png)](pusht/README.md)

[PlaygroundSim.jl](playground/README.md) 直接读取 Google DeepMind MuJoCo Playground 的六份官方 ONNX，支持四足、人形和灵巧手控制。可用 Julia 复跑 21 段闭环任务，生成离线交互报告，与上游 Python 控制器逐项核对。

[![MuJoCo Playground 六套官方策略](playground/results/preview.png)](playground/README.md)

## G1 运控

[MimicNow.jl](mimicnow/README.md) 直接运行官方十组 G1 控制器，支持 Julia 世界模型训练、困难动作筛选、带历史动作的状态恢复和 PyTorch CPU 微调。四段完整 Holosoma 平地回放共 14,744 步，均通过高度和倾斜判据。另一次攀爬动作迁移在第 152 步触发高度阈值。查看[逐步数值对照](mimicnow/results/full_parity.json)与[课程记录](mimicnow/results/curriculum.json)。

[![MimicNow G1 动作跟踪与误差](mimicnow/results/preview.png)](mimicnow/README.md)

[Holosoma.jl](holosoma/README.md) 在 Julia 中直接读取 Amazon FAR 的六套官方 ONNX。可离线运行 Unitree G1 和 Booster T1 的速度跟踪、G1 的全身舞蹈策略。支持把人体标记点重定向为 50 Hz G1 动作，送入 MuJoCo 做 PPO 或 FastSAC 小规模微调，再导出带新动作的 ONNX。查看[六套模型逐帧对照](holosoma/results/parity.json)和[三箱地形与接触校正](holosoma/README.md#三箱地形与接触校正)。

[![Holosoma 双策略舞蹈闭环对照](holosoma/results/dance.png)](holosoma/README.md)

使用 Python 3 标准库从仓库里的实测记录生成[离线运控实验室](examples/robotics_lab.py)，用浏览器打开新文件即可查看。生成器会复算双环参考路线、匹配走停回合并核对踏石承重记录，无需 Julia、MuJoCo 或额外下载。

```sh
python3 examples/robotics_lab.py robotics.html
```

打开[判据复核](examples/ROBOTICS_LAB.md)，选择起点 A。把横向偏移上限从 50 厘米收紧到 25 厘米，原策略和制动后等待的通过数从 13 比 11 变为 6 比 8。可导出 120 对原始回合的重新评分和阈值扫描表。

<details>
<summary>查看实验室截图</summary>

![G1 双环转向实验，三组实际路线与参考轨迹对照](examples/robotics_lab.png)

</details>

- **双环转向**　拖动时间轴，查看 G1、H1 和 H1-2 的 8 字轨迹。G1 在 40 秒路线上的位置均方根误差从原始指令的 2.378 米降至仅航向反馈的 0.153 米，再降至航向和位置反馈的 0.051 米。[指令与九次仿真](unitree/README.md#8-字转弯实验)
- **走停重启**　制动后增加等待，在原有扰动中从 35/60 提高到 36/60，在新增扰动中从 40/60 降到 33/60。逐回合查看延迟帧数和跌倒时刻。[随机走停实测](supervisualmimic/results/balance/README.md#制动后的重启时机)
- **踏石跨区**　同样四个起点，三种策略分别前进和后退。教师后退时有一局走满 10 秒、骨盆越界，但只测到一只脚在界外承重。[双向跨地块评估](rpl/results/stones/crossing/README.md)

要运行十个 Julia 项目的 CPU 测试和两套 Python 检查，按[运控回归说明](docs/OFFLINE_REGRESSION.md#g1-运控回归)安装各包依赖后使用 `python3 scripts/check_all.py --profile robotics --jobs 2 --timeout 1800 --output ../robotics-tests`。这些检查可离线运行，重跑闭环仿真需要按各包说明另备场景和动态库。

[SuperVisualMimic.jl](supervisualmimic/README.md) 用原生 Julia 运行 G1 的官方视觉跑酷权重，复现深度相机、MuJoCo 闭环和基于世界模型的双编码器训练。支持纯视觉消融、断点续训和双模式越障评分。新增[平地站立、行走与重启实验](supervisualmimic/results/balance/README.md)，包括从零训练的本体反馈步态和周期 LQR。另见[随机重启与长距离横漂](supervisualmimic/results/balance/recovery/README.md)和[最后停步稳定性](supervisualmimic/results/balance/stops/README.md)的配对实测。查看[障碍路线实测与数值对照](supervisualmimic/results/README.md)。

[UnitreeRLGym.jl](unitree/README.md) 用 Julia 直接加载宇树 G1、H1 和 H1-2 的官方 LSTM 权重。离线回放 480 帧，或在 MuJoCo 比较[原始直行与循线反馈](unitree/results/paths.svg)的 60 秒轨迹。

[RPL.jl](rpl/README.md) 独立复现 Amazon FAR RPL。Julia 可直接加载 G1 官方教师和双相机学生，训练 PPO-MA、运行 DAgger 蒸馏并在 MuJoCo 中闭环评估。[踏石跌倒对照](rpl/results/stones/README.md) 分别检验足底接触和跨地块行走。

[原生 Julia NablaEngine 与 ∇Mimic](motion/notes/nablaengine.md)支持浮动基座刚体、地面摩擦和控制步的反向求导。先运行 `julia -O0 --startup-file=no --project=motion motion/scripts/nabla_demo.jl` 优化双连杆末端位置，无需机器人文件。用 G1 训练 NablaMimic 时，给 `motion/scripts/mimic.jl` 加 `--engine native` 即可切换仿真和梯度后端。已有 G1 XML 时可用 Julia 生成 NPZ、训练并回放。[站立抬臂实验](motion/notes/balance.md)用同一组权重比较平衡反馈开关，在 Julia 和 MuJoCo 上均从完成 2 段提高到 6 段。[30 轮训练对照](motion/notes/stability.md)比较有限窗口与末端价值两种策略目标，并直接回放末轮权重。[60 轮对照](motion/notes/averaging.md)逐轮保存在线权重与平均权重，可离线重建任意一轮的部署策略。用[多动作选优](motion/notes/selection.md)复测历史快照，检查短动作得分能否预测 8 至 12 秒动作的完成情况。

[SuperMimic 多动作训练](motion/notes/multiclip.md)用两条长度不同的动作训练四种跟踪器，另用双臂动作选择检查点。还可将两个教师策略蒸馏成一个小网络，或用五段连续指令检查 XSoma 的速度跟踪。运行 `julia -O0 --startup-file=no --project=motion motion/scripts/mimic_distill.jl` 可以先做无需机器人模型的蒸馏实验。

[SuperMimic 闭环微调](motion/notes/refinement.md)通过 DAgger 收集学生实际访问的状态，也可以通过交叉熵方法搜索关节偏置。G1 仿真中，三次搜索都让离线学生完成了原来在第 80 步摔倒的 105 步右臂动作，三次都未完成新的 180 步双臂动作。

[MotionControl](motion/README.md) 包含 SuperMimic 动作跟踪、Watch Your Step（WYS）落脚预测和 Terrain-Grounded Imagination（TGI）地形动力学。InstantTrack、BlinkMimic、XMimic、XSoma 和 ∇Mimic 提供 [Lux / Reactant / XLA 全规模训练与上游评测](motion/xla/README.md)及 [Julia CPU 算法实验](motion/notes/mimic.md)。∇Mimic 使用上游名称 NablaMimic，也接受 DeltaMimic 作为输入别名。基础回归只用 CPU，无需下载机器人模型或策略权重。

```sh
julia --startup-file=no --project=motion -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=motion -e 'using MotionControl; @show SuperMimic WatchYourStep TerrainGroundedImagination'
python3 scripts/check_all.py --only motion --output /tmp/re-motion-test
```

## 轻量数值核心与持续验证

[数值核心](core/) 支持 Julia 1.10 及以上版本，独立于仓库根目录的求解器环境。

```sh
julia --startup-file=no --project=core examples/core_demo.jl
julia --startup-file=no --project=core -e 'using Pkg; Pkg.test()'
julia --startup-file=no --project=core scripts/notebook_inventory.jl --check
```

`using JuliaFun`（在 `--project=core` 下）提供 `nearest_segment_index`、`get_line_segments_points`、`bicycle_velocity`、`bicycle_step`、`bicycle_step_jacobian`、`bicycle_rollout`、`ellipse_value/ellipse_gradient`、非破坏式状态/路点变换和 `sinusoidal_time_embedding`。它是独立的轻量数学 API，不替代现有 `JuliaFunBicycle/Traj/AStar` 模块。

当前可复现 CARLA 默认入口是已验证的12/12基线，运行 `python3 e2e/carla/baseline.py --output ../my-baseline-demo`。它先校验本地权重hash和环境，再实时执行图像→Julia策略→CARLA反馈；失败候选不会自动成为默认模型。依赖、适用范围、全量回归与原条件复核见[稳定交付说明](docs/CARLA_BASELINE_DELIVERY.md)和[完整实测总报告](docs/CARLA_DELIVERY_RESULTS.md)。权重/数据仅本地，clone代码不能自动得到模型。

CI 缓存 Julia depot 与 pip 依赖，同一分支的新推送会取消旧运行。Julia 1.10/1.12 运行 core 回归、车辆轨迹实验、全仓库语法与 Pluto 元数据检查、并联踝测试和 notebook。Julia 1.12 额外运行 embedding、diffusion、astar、traj、rl、motion、unitree、rpl、supervisualmimic、holosoma、mimicnow、playground、pusht、act、tdmpc2、dl、exp 和 E2E CPU 测试。WaterLily 与 DesktopVisual 的独立工作流按改动路径触发。可在 [GitHub Actions](https://github.com/beamiter/ReproduceEverything/actions) 查看各提交结果。

### 复用训练与推理缓冲区

| 如果在循环中反复执行 | 可复用的接口 | 每次调用后需要保留的内容 |
| --- | --- | --- |
| 强化学习经验回放 | [`sample_batch!`](rl/OPTIMIZATION_REPORT.md#复用回放采样数组) 支持均匀、累积分布和索引树采样 | 下一批会覆盖输出数组。跨批保留的槽位、样本和权重需自行复制 |
| 多段车辆轨迹求导 | [`bicycle_rollout_pullback!`](core/README.md#哪段转向最影响终点) 一次反传求终端目标对每段转角、速度和时长的梯度 | 每次覆盖输出向量。10,000 段 Float64 指令的[预热基准](benchmarks/bicycle_pullback.jl)中，复用输出时新增堆分配为 0 B |
| 车辆轨迹重规划 | [`search_path(...; workspace=ws)`](astar/OPTIMIZATION_REPORT.md#连续重规划中的工作区复用) | 返回路径有独立存储。并行搜索各用一个工作区 |
| 双足策略逐步推理 | [`ScratchWalk.Controller`](tdmpc2/SCRATCH.md#推理基准) 支持残差 PPO 和 TD-MPC2 | 每个环境单独保存控制器和动作向量。新回合从第 0 步开始 |

### 统一离线回归

在 Linux 上使用 Julia 1.12.6、Python 3 标准库和系统 gzip 即可跑 33 套轻量检查。先选择一个新目录，再核对代码与日志。最后一条命令列出需要复测的套件，全部通过时列表为空。

```sh
python3 scripts/check_all.py --profile portable --jobs 2 --output /tmp/reproduce-portable
python3 scripts/check_report.py --current --require-profile portable /tmp/reproduce-portable
python3 scripts/check_all.py --retry-from /tmp/reproduce-portable --list
```

如果同一套件跑过多次，使用 `python3 scripts/check_report.py --verify --attempts first retry` [核对每次结果与累计用时](docs/OFFLINE_REGRESSION.md#核对复跑结果与累计用时)。将两个目录换为实际报告路径，按先后顺序传入。附加 `--json` 后可把输出交给[离线报告页](docs/regression_viewer.html)。

要从多份报告中找出还需补测的套件，运行 `python3 scripts/check_report.py --plan-retry repair first retry`。[补跑计划](docs/OFFLINE_REGRESSION.md#从多份报告生成补跑命令)会逐套检查源码、日志和计数，给出重跑与合并核验命令。加 `--confirm-recovered` 可为同一输入下失败后仅通过一次的套件安排再次确认。

用 `--json` 导出的计划可以载入[回归查看器](docs/regression_viewer.html)。[补测清单](docs/OFFLINE_REGRESSION.md#在离线报告里核对补测清单)把必需补测和建议确认分开，按源码、日志、计数或覆盖原因筛选，支持导出当前清单。

[按 Git 改动选择回归](docs/OFFLINE_REGRESSION.md#按-git-改动选择回归)可以只跑涉及的套件。下面比较当前分支与 `origin/master` 的共同祖先，包括工作区内的改动。若只关心尚未提交的修改，可改用 `base=$(git rev-parse HEAD)`。第一条 Python 命令列出待测项，只有列表非空时才需要执行后两条。

```sh
base=$(git merge-base origin/master HEAD)
python3 scripts/check_all.py --changed-since "$base" --profile portable --list
python3 scripts/check_all.py --changed-since "$base" --profile portable --jobs 2 --output ../changed
python3 scripts/check_report.py --require-changed-since "$base" --changed-profile portable ../changed
```

用 `python3 scripts/check_report.py --sort slowest ../changed` 找出耗时最长的套件。已有上一次的运行目录时，可加 `--baseline ../before` 并改用 `--sort delta` 对照两次耗时。输入、并发度或断言数量不同的项目会单独标记。[计时条件和离线对照](docs/OFFLINE_REGRESSION.md#哪些套件耗时最长)

准备拆分 CI 作业时，运行 `python3 scripts/check_shards.py --profile portable --count 3 --jobs 2 --balance-from /tmp/reproduce-portable`，用上面的 portable 报告对比轮转与按历史耗时均衡的安排。各片完成后，加上 `--actual` 和各片目录即可[核对计划与本次耗时](docs/OFFLINE_REGRESSION.md#用本次记录核对计划)。估计值不含排队和环境准备时间。

将 `--count 3` 换成 `--max-count 6 --target-seconds 350`，可[按资源预算选择分片数](docs/OFFLINE_REGRESSION.md#按资源预算选择分片数)。规划器列出预计能在 350 秒内完成的最少分片及运行命令。如果目标无法达到，它会说明原因并列出估计最快的方案。

最近只重跑了几个套件？可为每份近期报告加一个 [`--refresh-from`](docs/OFFLINE_REGRESSION.md#用近期部分回归更新耗时)。规划器核验报告和日志后更新这些套件的耗时，其他套件沿用基准。加 `--json` 保存结果，再用[离线分片查看器](docs/shard_viewer.html)比较两种分配方式。

如果多次运行的用时差异很大，可用 [`--sample-from`](docs/OFFLINE_REGRESSION.md#用多轮实测估计耗时和波动) 汇总多份历史报告。默认按各套件的中位数估时，`--statistic max` 改用各自的最大实测值。查看器会列出样本数、范围和运行条件的差异。同机并行时，资源竞争仍可能让耗时超出历史范围。

已有一轮未参与估计的完整分片结果时，用 [`check_holdout.py`](docs/OFFLINE_REGRESSION.md#在同一批分片上比较三种估时方法) 固定实际分配和并发度，比较基准、中位数和最大值。将 JSON 交给[离线查看器](docs/holdout_viewer.html)，可逐片追查低估最多的套件。

在 Julia 1.12 环境下先按各模块说明执行 `Pkg.instantiate()`，包括 `bicycle/` 和 `waterlily/` 的独立环境。Python 依赖见 `e2e/carla/requirements-camera.txt`。回归入口复用已安装依赖，不启动 CARLA。

```sh
python3 scripts/check_all.py --list
python3 scripts/check_all.py --timeout 3600 --output /tmp/juliafun-check
# 可选并行模式，每次使用新目录
python3 scripts/check_all.py --jobs 4 --timeout 3600 --output /tmp/juliafun-parallel
# 修改后的定向复核；报告明确标记为子集运行
python3 scripts/check_all.py --only core,embedding,diffusion,python,runner --output /tmp/juliafun-targeted
```

`--julia /path/to/julia` 可指定解释器，默认读取 `JULIA` 或 PATH。脚本沿用当前的 `JULIA_DEPOT_PATH`，未设置时使用 Julia 默认路径。默认每套 900 秒，完整 E2E 为 2,400 秒。显式传 `--timeout` 会统一覆盖全部套件，实际时限可查看报告的 `timeout_seconds`。输出目录必须全新，逐套日志和原子更新的 `summary.json` 保留成功、失败、启动错误、超时和中断。`complete` 表示所选套件均已处理，`status` 表示是否通过，`full_run` 区分完整矩阵与子集。失败后继续收集其它套件结果，中断时停止后续套件并清理本次创建的进程组。

默认串行运行。`--jobs N` 最多并发 N 套检查，适合内存充足的多核 CPU。每套检查各自计时，报告按选择顺序排列。并行运行期间可以读取 `summary.json` 查看正在执行的套件。超时清理不会暂停其它套件的计时。POSIX 上中断会清理本次创建的进程组，Windows 仅清理直接子进程。

完整矩阵现有 59 套检查，涵盖机器人策略、G1 运控、车辆轨迹实验室、固定端点 jerk 投影、流匹配跨模块梯度验证、自适应积分解析解核对、A* 穷举对照、回报和策略梯度交叉核验、网格世界训练、Transformer 合成序列复制训练、定时轨迹、位置极值、触限运动、自由终点、移动目标拦截、并联踝数值、路点规划联用与 notebook 执行、DesktopVisual、WaterLily 及无消费者生命周期。A* 和轨迹测试生成的图保存在本次输出目录的 `plots/astar/` 和 `plots/traj/` 下。直接运行模块测试时仍写入各模块的 `plots/`。

最终报告的 `test_counts` 分开列出通过、broken、跳过和预期失败项。只有正常退出且输出完整统计的测试套件才贡献通过项数。无法计数的套件列入 `unavailable`，无断言总数的示例与数值审计列入 `other`。后两类的执行状态仍可在 `results` 中查看。

```sh
python3 scripts/check_report.py --current --require-all /tmp/juliafun-check
python3 scripts/check_report.py /tmp/juliafun-check /tmp/juliafun-targeted --json
```

汇总工具只读，支持输出目录或 `summary.json` 文件，按参数从旧到新合并。复测会替换同名套件，失败或中断后未启动的套件不会沿用旧成功记录。多份报告标记为 `merged`，每套保留来源编号。日志须与对应的 `summary.json` 放在同一目录。新版报告记录源码、项目清单和各套日志的 SHA-256。

可用 `--verify` 核对各来源是否一致，`--current` 同时比对当前检出目录，`--require-all` 还要求覆盖所有当前套件。旧报告可以继续查阅。失败、未完成、测试项数缺失或已记录摘要的日志不匹配时，汇总命令会返回非零退出码。详见[离线回归结果核对](docs/OFFLINE_REGRESSION.md)。

在仓库中打开 [离线报告查看器](docs/regression_viewer.html)，可载入 `check_report.py --json` 生成的汇总，按名称筛选套件、查看日志核验状态，或[对照两次测试](docs/OFFLINE_REGRESSION.md#浏览和对照两次结果)。当前报告和对照报告可以一起保存为单个 HTML 文件。

### 多进程 Ape-X DQN 延迟奖励实验

[三步选择实验](examples/RL_APEX.md)让两个 Julia 进程以不同探索率收集经验，共用一个优先回放池。立即拿 0.5 分，还是等两步拿 1 分？折扣系数为 0.5 时，五个种子全部选立即领取。改成 0.9 后，五个都改选等待。[十组实测](evidence/rl-apex/results.txt)中，全部动作价值与解析解的最大绝对误差低于 0.000011。

```sh
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/apex_dqn.jl
```

以下三种模式可任选一种，在命令末尾加上对应参数。

`--live` 让进程按实际完成顺序交付，再用记录的顺序从零复训，对照 16 份采集报告和 10 个动作价值。

[`--remote`](examples/RL_APEX.md#让独立进程维护回放池) 让第三个工作进程维护优先回放池。[同机对照](evidence/rl-apex/replay.txt)中，256 次更新的采样槽位、权重、损失和 TD 误差都与主进程维护回放池时一致。学习期间若槽位被新经验覆盖，服务会跳过旧经验的优先级写回。

[`--restore`](examples/RL_APEX.md#从断点更换回放进程) 在第 128 次更新后保存回放池，移除原回放进程并让备用进程接手。[恢复后的 128 次更新](evidence/rl-apex/restore.txt)与连续训练逐次一致。学习进程和两个采集进程在此期间保持运行。

要验证退出 Julia 后能否抽到相同的经验，可运行[跨会话测试](examples/RL_APEX.md#跨会话核对抽样)。它在新会话中加载回放池，核对后续 32 批抽样，并检查新池是否拒绝旧会话的写回请求。

[整个训练会话的恢复示例](examples/RL_APEX.md#恢复整个训练会话)在第 112 次更新后保存两个网络、优化器动量、待交付的采集批次和回放池。新会话可直接续训，也可交换两个采集进程的分工，逐次对照余下的 144 次更新。

[自动续训实验](examples/RL_APEX.md#学习进程退出后自动续训)让学习进程在第 149 次更新后退出。监督脚本从第 128 次更新的断点重启，核对重算的 21 次更新，并生成可与连续训练逐字节比较的日志。

进程仍在运行却不再完成更新时，可启用[超时重启](examples/RL_APEX.md#学习进程不再更新时自动重启)。例如 `--startup-timeout 480 --stall-timeout 30` 给每次启动预留 480 秒，收到首条完整更新后允许间隔 30 秒。默认关闭，按机器负载调整。

监督脚本本身退出后，可在同机相同环境下用 `python3 scripts/apex_supervisor.py RUN_DIR --resume` 继续尚未完成的实验。将 `RUN_DIR` 换成自己创建且带有 `run.json` 的可信私有目录。[恢复条件与实测](examples/RL_APEX.md#监督进程中断后继续训练)

要[离线复核训练记录](examples/RL_APEX.md#离线复核训练记录)，在进程退出后运行 `python3 scripts/apex_audit.py RUN_DIR --reference evidence/rl-apex/updates.txt --require-complete`。去掉 `--require-complete` 还能检查中断进度和预计恢复位置。复核只需 Python 标准库，不会加载模型。

如需[在另一台机器复核更新记录](examples/RL_APEX.md#在另一台机器复核更新记录)，可加 `--export review.json`。接收方运行 `python3 scripts/apex_audit.py --bundle review.json --reference evidence/rl-apex/updates.txt` 即可核对更新顺序、重算部分与参考日志。审阅包不含模型或断点，无法用来续训。

仓库附有两份完整记录和两份中断副本。下面的命令会[交叉比对四份审阅包](examples/RL_APEX.md#交叉比对多份审阅包)，把结果保存为可在[离线覆盖图](docs/apex_viewer.html)中打开的 JSON。四份记录共同匹配前 128 次更新，全部 256 次更新都有至少两份记录可核对。

```sh
review=evidence/rl-apex/review
python3 scripts/apex_compare.py "$review/stall.json" "$review/boundary.json" \
    "$review/stall-prefix.json" "$review/boundary-prefix.json" \
    --reference evidence/rl-apex/updates.txt --pairs --json > comparison.json
```

加上 [`--pairs`](examples/RL_APEX.md#逐对核对中断与分歧) 后，四份包和参考日志会产生 10 组配对。即使一份包在第 128 次更新后中断，仍能看到两份完整包与参考日志都逐行匹配到第 258 行。遇到收益报告分歧时，可查看原始数值和差值。

### 多进程 R2D2 记忆实验

[多进程 R2D2 实验](examples/RL_R2D2.md)让两个 Julia 工作进程用不同的探索率玩同一个记忆游戏。第一步看线索，第三步才作答。每轮开始时，主进程把最新的 GRU 发给两个进程，收齐轨迹后按序列优先级训练。[五个种子的同步训练结果](evidence/rl-r2d2/results.txt)一致，保留线索时两题都答对，遮住线索时只能答对一题。四个动作价值与解析解的最大绝对误差低于 0.0062。

```sh
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/r2d2.jl
```

加上 [`--pipeline`](examples/RL_R2D2.md#采集下一轮时训练当前批次)，两个进程会在主进程训练时采集下一批。日志会显示每批使用的策略版本和入库时落后的更新次数。

[独立采集与顺序重放](examples/RL_R2D2_STREAM.md)让快进程连续交回多批数据。用同一个种子训练两次，前五批的进程顺序分别是 2、2、1、2、2 和 2、1、2、2、1。运行 `julia -O0 --startup-file=no --project=rl examples/r2d2_stream.jl --replay` 可按归档顺序重新训练五组模型。

[备用进程接管实验](examples/RL_R2D2_STREAM.md#采集进程退出后如何接管)中途移除一个工作进程。加上 [`--timeout`](examples/RL_R2D2_STREAM.md#采集进程停滞后如何接管) 可模拟采集器停滞，观察备用进程接管和旧结果迟到。两次实验的 24 条序列均与无故障对照逐项一致。

[断点续训实验](examples/RL_R2D2_STREAM.md#学习进程退出后如何续训)在第 70 次更新后退出，由新的 Julia 进程完成剩余 130 次更新。合并日志与连续训练逐字节一致。

[学习进程自动重启](examples/RL_R2D2_STREAM.md#学习进程异常退出后自动重启)每 5 批保存一次断点。第 8 批结束时退出，监督脚本会从第 6 批重新训练。每次尝试保留独立日志，最终日志中每批只出现一次。

加上 [`--stall-timeout 25`](examples/RL_R2D2_STREAM.md#检测训练停滞) 可检测训练停滞。首批完成后，如果连续 25 秒没有完成新一批训练，监督脚本会清理旧进程并从最近的断点重启。

监督脚本自身中断后，可用 [`--resume`](examples/RL_R2D2_STREAM.md#监督进程退出后如何恢复) 继续原目录中未完成的训练。Linux 上的清理进程会在旧任务退出前保持目录锁，避免两个学习进程同时写入。

[离线迁移](examples/RL_R2D2_STREAM.md#离线迁移未完成的训练)可把中断的训练导出成 ZIP，在同平台、同版本的另一份仓库中导入并续训。演练在第 13 批中断，恢复时从第 11 批重算，最终日志与连续训练逐字节一致。

用 [`prepare` 和 `verify`](examples/RL_R2D2_STREAM.md#验证两端的训练结果) 可以分两步复测迁移。目标端先核对整包摘要，续训后分别报告日志是否完全一致，以及动作价值与归档、解析解的差异。

### 延迟奖励、探索和离线策略迭代

[五步决策实验](examples/RL_DELAYED_CHOICE.md)先让 R-MAX 从零收集 4,720 次交互，再把同一批记录交给 LSPI 和三个风险水平的 Expectile Q-learning。确定的 0.225 分与延迟抽奖之间，LSPI 选择继续，τ = 0.2 的策略选择立即领取。实验附解析解与逐项对照。

```sh
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/rl_delayed_choice.jl
```

还可分别试用 [True Online TD(λ) 与 SARSA(λ)](rl/TRUE_ONLINE.md)、[Expectile TD、SARSA 与 Q-learning](rl/EXPECTILE_CONTROL.md)、[R-MAX 与 MBIE-EB](rl/OPTIMISTIC_MODEL.md)和 [LSTDQ 与 LSPI](rl/LEAST_SQUARES.md)。

### Batch BB 序列决策与任务适应

两根拉杆中只有一根能得分，换回合后最优臂保持不变。RL² 在第一回合试一次，第二回合就有 99.998% 的概率选对。清空记忆和上次反馈，成功率回到 50%。这两个结果来自对同一组训练任务的全部 16 条路径求和。

[六个 CPU 实验](examples/RL_ADAPTATION.md)还演示了 LinUCB 和线性 Thompson 采样、精确策略梯度和自然策略梯度、表格 TRPO、MAML、FOMAML、Reptile、带序列回放的循环 Double DQN 和离散动作 Decision Transformer。下列命令分别演示跨回合记忆和按目标回报选动作。全部数值见[运行记录](evidence/rl-adaptation/results.txt)。

```sh
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/rl2.jl
julia -O0 --startup-file=no --project=rl examples/decision_transformer.jl
```

### Batch BA 离线评估与策略改进

一条只出现过一次的动作恰好拿了大奖。FQI 从这份日志学到的策略，样本内估值为 7.2，放回真实环境后期望回报只有 −0.9。SPIBB 把罕见动作的选择概率保持在 5%，同一任务上的期望回报为 1.665。

[五个 CPU 实验](examples/RL_BATCH.md)还演示了六种离线策略估计方法、FQE 与 KL 正则化策略改进、连续动作 BCQ、SQIL、GAIL，以及用动力学模型生成短轨迹的 MBPO。运行前两个实验即可重现估值偏差，所有输出见[运行记录](evidence/rl-batch/results.txt)。

```sh
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/off_policy_evaluation.jl
julia -O0 --startup-file=no --project=rl examples/batch_control.jl
```

### Batch AZ 模型规划、自我对弈与连续控制

[七个 CPU 实验](examples/RL_PLANNING.md)覆盖有限状态动态规划、CEM 和 MPPI、UCT 和 PUCT、AlphaZero、连续动作 CQL、MADDPG 与 Option-Critic。数据均在本地生成，使用现有 `rl` 环境。

在每次取一颗或两颗石子的双人任务中，AlphaZero 用 256 局自我对弈训练。关闭搜索后，策略在有必胜走法的 6 个局面都选对了动作，价值网络在 8 个局面都判断对了胜负。[运行记录](evidence/rl-planning/results.txt)还列出了树搜索面对能识破陷阱的对手时，怎样在收益与风险之间选择。

```sh
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/tree_search.jl
julia -O0 --startup-file=no --project=rl examples/alphazero.jl
```

### Batch AY 回报估计与多智能体策略

[六个 CPU 实验](examples/RL_RETURNS.md)涵盖 FQF、MAPPO、COMA、连续动作 IQL 和 AWAC、V-trace、SMDP Q-Learning、选项内 Q 学习、首次访问和每次访问蒙特卡洛控制，以及加权重要性采样蒙特卡洛控制。

在两人协作实验中，团队只有在两人都正确报告各自信号时才能得分。MAPPO 和 COMA 的联合成功概率从 25% 分别升至 99.84% 和 99.52%。队友答错时，自己换动作能否改变结果？[实验输出](evidence/rl-returns/results.txt)记录了 COMA 为两名智能体分别算出的优势值。

```sh
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/multiagent_policy.jl
julia -O0 --startup-file=no --project=rl examples/options.jl
```

### Batch AX 多智能体协作与模仿学习

[六个 CPU 实验](examples/RL_TEAMS.md)演示 VDN、QMIX、离散 SAC、离散 AWAC、Soft Q-Learning、SQIL、GAIL、TD3+BC、ICM、表格 Double Q-Learning 和优先扫描。每个示例都在本地生成数据，并用解析解、穷举或受控对照核对结果。

两名智能体只看自己的信号和当前阶段，各自选择要上报的信号。VDN 和 QMIX 均在全部 8 个状态选对了联合动作。检查 32 个状态动作对时，VDN 的平均绝对估值误差为 0.12503，QMIX 为 0.01290。指南解释了这个任务中共享局部网络为何限制了加法模型的估值精度。

```sh
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/cooperative_control.jl
julia -O0 --startup-file=no --project=rl examples/imitation.jl
```

### Batch AW 连续 PPO、风险决策与探索

[六个 CPU 实验](examples/RL_EXPLORATION.md)覆盖连续动作 PPO、IQN、离散 BCQ、行为克隆、SARSA(λ)、Watkins Q(λ)、UCB1、Thompson Sampling、EXP3 和随机网络蒸馏。每个示例生成自己的训练数据，并核对学到的策略或估值。

在同一张 4 × 4 网格中，日志从未记录向上动作，向下动作最常见。行为克隆能从 3 个起点走出最短路。固定训练后的 BCQ 网络，把推理时的相对概率阈值依次设为 0、0.3 和 1，走出最短路的起点数分别是 0、14 和 3。

```sh
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/gridworld_bcq.jl
julia -O0 --startup-file=no --project=rl examples/continuous_ppo.jl --smoke
```

### Batch AV 八种强化学习算法与五个 CPU 实验

[训练与验证指南](examples/RL_CONTROL.md)包含 TD3、SAC、离散 CQL、离散 IQL、QR-DQN、Rainbow DQN、Expected SARSA 和 Dyna-Q。五个示例在本地生成数据，使用现有 `rl` 环境。

连续控制实验用可手算的两步调节器检验策略。三个种子下，TD3 和 SAC 的平均代价分别为 0.07460 和 0.07403，解析最优为 0.07357。离线实验从网格数据中移除“向上”动作，并故意高估这个动作的初始价值。训练后 CQL 和 IQL 从 14 个起点都能走出最短路。

```sh
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=rl examples/continuous_control.jl --smoke
julia --startup-file=no --project=rl examples/gridworld_offline.jl
```

### Batch AU 给每个 GridWorld 起点设置绕路上限

[绕路预算实验](examples/GRIDWORLD_BUDGET.md)复用六张地图的 5,510 份 Q 表，比较只要求到达和最多多走 0、2、4 步的选点规则。在 3,744 个评测时点里，要求每个起点都走最短路后，全通过次数从 3,691 增至 3,710，无合格候选的回退次数从 28 增至 34。改善集中在三条训练记录中。

用 Python 标准库生成离线页面。默认案例从 (2,1) 出发，两份模型分别走了 16 步和 14 步。可切换地图、检查点、起点和选点规则，导出两条路线的逐步 CSV。

```sh
python3 examples/export_gridworld_budget.py evidence/gridworld-transfer gridworld-budget.html
```

[![同一起点的图筛选和零步预算路径对比](evidence/gridworld-budget/budget.png)](examples/GRIDWORLD_BUDGET.md)

[六图达标分析](examples/GRIDWORLD_BUDGET.md#六张地图同时达标要训练多久)比较同一编号的种子在六张独立训练地图上的表现。分段学习率和优先回放下，最新模型在基础更新 1,100 次时首次有 12 个种子同时达标，此后仍会退步。图筛选从 900 次起的各个记录点都保持 12/12。

### Batch AT 跨地图选点与模型恢复

[六张地图的选点对照](examples/GRIDWORLD_TRANSFER.md)使用同一组历史候选比较五种规则。固定学习率下，直接使用最新模型时，全起点最短路的通过率为 69.18%。排除会循环或进入陷阱的策略后按残差选点，通过率为 98.02%。分段降低学习率时，两个结果分别为 98.77% 和 99.15%。[分组结果图](evidence/gridworld-transfer/transfer.png)

[Julia 在线选点器](examples/gridworld_picker.jl)可以保留模型状态并报告是否回退。运行下面的命令生成离线页面，可复查避开循环、到达但绕路和无合格模型三个案例。

```sh
python3 examples/export_gridworld_transfer.py evidence/gridworld-transfer /tmp/gridworld-transfer.html
```

### Batch AS 回放补抽与检查点选择

[三组配对实验](examples/GRIDWORLD_REFRESH.md)分别使用 24 个新种子。每十批轮转补抽一批能限制经验的最长等待时间，但新种子上全部起点都走最短路的时点比例没有提高。另一组实验中，严格上升筛选与最小残差结合后，全通过率为 95.24%，同组最新模型为 89.20%，单用最小残差为 95.02%。筛选增量只来自一个种子。

[结果图](evidence/gridworld-refresh/study.png)按种子组分开显示。以下命令可查看历史案例及补抽组的交互曲线。

```sh
python3 examples/export_gridworld_refresh.py evidence/gridworld-refresh /tmp/gridworld-refresh.html
```

### Batch AR 地图规模、回放和学习率

[六张网格地图的配对实验](examples/GRIDWORLD_SCALE.md)使用 12 个新种子，分别按相同更新次数和每条转移的平均抽样数比较。8 × 9 目标旁陷阱地图上，1,200 次更新时，提前降低学习率后，优先回放全起点最短路的种子数从 2/12 增至 8/12，均匀回放却从 6/12 降至 3/12。

用以下命令生成离线比较页面，点击地图名和起点可查看不同方案的路线。另见[种子 9622 的退化与恢复](evidence/gridworld-scale/exit-9622.png)。

```sh
python3 examples/test_gridworld_scale.py
python3 examples/export_gridworld_scale.py evidence/gridworld-scale /tmp/gridworld-scale.html
```

### Batch AQ 最短路策略的稳定性

在 [Double DQN 配对实验](examples/GRIDWORLD_STABILITY.md) 中，种子 9602 学会最短路后又出现了撞墙循环。对另外 12 个种子，默认 DSW 配置下保持固定学习率时，均匀回放有 7 个种子、优先回放有 2 个种子在第 1,200、1,800 和 2,400 次更新时都走出全部 14 条最短路。第 601 次更新起把学习率降到十分之一后，两种回放均为 12/12。结论限于这组固定网格和预算。

可直接用 Python 标准库核对 600 个检查点，并生成[离线双网格页面](examples/export_gridworld_stability.py)。页面打开后可选起点、回放优先级、种子和训练次数，逐格比较路线与 Q 值。

```sh
python3 examples/test_gridworld_stability.py
python3 examples/export_gridworld_stability.py evidence/gridworld-stability/native /tmp/gridworld.html
```

### Batch AP 轨迹回放和跨主机训练对照

- [轨迹实验室](examples/MOTION_LAB.md)可在距离曲线上逐窗查看速度、加速度和加加速度的均方根，并导出统计 CSV。[自适应积分复核](benchmarks/motion_replay.jl)从两轴加速度指令正反向重建运动，覆盖 750 个窗口。
- [网格世界 Double DQN](examples/GRIDWORLD_REPLAY.md)在两台主机上逐步比较回放采样接口。DSW 默认配置中，均匀和优先回放分别有 35/42 和 40/42 个起点走出最短路径。统一 Julia 和 BLAS 设置后，两端的训练摘要和评测文件逐字节一致。
- [离线回归](docs/OFFLINE_REGRESSION.md)新增 `motion_replay` 和 `gridworld_replay`。语法检查和笔记本索引会跳过训练快照，避免重复统计旧代码。

### Batch AO 相邻窗口、回放采样与窄脉冲

- [轨迹统计](traj/OPTIMIZATION_REPORT.md)可用 `motion_metrics(index, edges)` 一次查询多个相邻窗口。三轴、1,000 个窗口的 DSW 基准中，耗时中位数从 175.50 ms 降至 50.80 ms，统计结果与直接积分一致。
- [优先经验回放](rl/OPTIMIZATION_REPORT.md)可用 `sample_batch!` 复用输出数组。预热后每批抽取 64 个整数，采样本身的分配量从 1,472 字节降至 0 字节。
- [自适应积分](diffusion/OPTIMIZATION_REPORT.md)支持用 `tstops` 指定步进边界。在已知三角脉冲起止时刻和峰顶时刻的算例中，49 次求值就能恢复只靠密集采样会漏掉的脉冲。

### Batch AN 转向偏差、滚动统计与大规模采样

- [车辆模型](core/README.md)提供单步解析导数，覆盖后轴、质心和前轴。实验室用它预测持续转向偏差造成的位置变化。
- [轨迹模块](traj/OPTIMIZATION_REPORT.md)修复了补齐和截断时间时的舍入误差，避免把终点之后的接触算入轨迹。[窗口索引](traj/benchmark_motion_metrics.jl)在 231 次查询中与直接积分逐项一致。
- [最优 A*](astar/OPTIMIZATION_REPORT.md)在没有自定义边判断时合并等价状态。五秒目标格示例中，扩展节点从 24,015 降至 11,448，路径代价相同。
- [自适应积分](diffusion/OPTIMIZATION_REPORT.md)支持按采样点回调。[优先经验回放](rl/OPTIMIZATION_REPORT.md)增加可选索引树，大池可以避免全量扫描，小池继续使用原有实现。
- [离线回归](docs/OFFLINE_REGRESSION.md)可按历史用时分片，并核对所有分片是否齐全。GitHub Actions 增加了可手动启动的双分片工作流。

<details>
<summary>展开以往升级与实验结果</summary>

### Batch AM 车辆推演、轨迹统计与分量容差

- [车辆模型](core/README.md)增加单步解析解与多段推演，可选择后轴、质心或前轴作为参考点。`bicycle_velocity` 现会拒绝布尔输入。
- [轨迹模块](traj/OPTIMIZATION_REPORT.md)的 `motion_metrics` 按时间窗口给出速度、加速度和加加速度的平方积分与均方根值。它使用精确有理数计算积分，适合离线核验。
- [流积分](diffusion/OPTIMIZATION_REPORT.md)可按特征、样本或单个分量分配绝对和相对误差容限。标量参数仍然有效。
- A* 和轨迹模块增加 Julia 1.12 版本清单。轻量矩阵和失败复测的使用方式见[回归说明](docs/OFFLINE_REGRESSION.md)。

### Batch AL 固定起终状态的轨迹参数

[轨迹模块](traj/OPTIMIZATION_REPORT.md)可用 `JerkBasis` 表示保持起终位置、速度和加速度的运动。
`bounded_jerk_plan` 按连续时间限值调整自由参数。运行 `julia --startup-file=no --project=traj benchmarks/jerk_coordinates.jl --stress` 可复核投影与限值对照。

### Batch AK 离线轨迹实验室

运行 `julia --startup-file=no --project=traj examples/motion_lab.jl /tmp/juliafun-motion.html`，即可在浏览器里拖动时间轴、调节半径和采样间隔、导出 CSV。[示例说明](examples/MOTION_LAB.md)展示了为什么每秒一次的测量可能错过一次真实接触。

### Batch AJ 连续最近距离

[轨迹模块](traj/OPTIMIZATION_REPORT.md)的 `closest_approach` 可检查运动点与移动球体的最小距离、首次接触和相切。两版 Julia 各通过 20,000 条直线、2,000 条曲线和 400 组多段轨迹的独立对照。运行 `julia --startup-file=no --project=traj benchmarks/closest_approach.jl --stress` 可复核。

### Batch AI E2E 测试与快速模式

聚合测试复用模型定义，并逐文件记录编译时间。运行 `python3 scripts/check_all.py --only full_e2e --fast-e2e --output /tmp/e2e-quick` 可关闭这套测试的编译优化。两种设置均通过 2,041 项检查，训练检查中有一个 Float32 刻度差异。详见[实测记录](e2e/OPTIMIZATION_REPORT.md)和[参数说明](docs/OFFLINE_REGRESSION.md)。

### Batch AH 指定速度并放开末加速度

[轨迹求解](traj/OPTIMIZATION_REPORT.md)支持对 `PVA(p,v,NaN)` 指定 `free_acceleration=true`，可按轴或路点设置。未开启时沿用末加速度零的默认值。两版 Julia 各复核了 100 万个可行目标及对应定时解。运行 `julia --startup-file=no --project=traj benchmarks/free_acceleration.jl --stress` 可复跑。

### Batch AG 最小代价搜索前瞻

[A* 搜索](astar/OPTIMIZATION_REPORT.md)可使用 `optimal=true, lookahead=8` 提前估计可达范围和剩余代价下界。6 万个离散场景与穷举一致，Julia 1.12.6 上扩展节点数减少 87.09%。运行 `julia --startup-file=no benchmarks/astar_guidance.jl` 可复核五个固定场景的耗时。默认行为不变。

### Batch AF Julia 1.12 依赖复现

五个学习模块新增版本清单，保留现有项目配置。工作区与干净副本初始化后的 480 项输入完全一致。DQN、PPO 和错位替换实验在两套依赖下重放的日志均逐字节相同。详见[版本对照](docs/OFFLINE_REGRESSION.md)。

### Batch AD 流匹配跨模块对齐

[扩散、实验和 E2E 的采样接口](docs/FLOW_SAMPLING.md)均按最后一维对齐时间向量，支持显式指定噪声和时间。运行 `julia --startup-file=no --project=e2e benchmarks/flow_consistency.jl --stress` 可复核 2 万批插值、三个输入的梯度和四种固定步长方法。

### Batch AC 条件双峰生成

[配对训练实验](examples/CONDITIONAL_FLOW_STUDY.md)区分分布拟合误差和数值积分误差。三个种子下，均匀时间与 logit-normal 时间的平均绝对分位误差为 0.0373 和 0.0566，后者的峰间比例更接近目标。运行 `julia --startup-file=no --project=diffusion examples/conditional_flow.jl` 可复核。

### Batch AB 可复现的流训练

[流训练](diffusion/OPTIMIZATION_REPORT.md)支持指定噪声、时间矩阵、时间分布和整网梯度范数上限。数值检查失败时，当步的权重、Adam 状态和移动平均参数保持原样。传入噪声和时间矩阵可复现同一批更新前损失。

### Batch AA 自适应流积分

[扩散模块](diffusion/OPTIMIZATION_REPORT.md)新增 `adaptive_integrate_field`，支持反向积分、按指定时刻取样和原地写入向量场输出。四种固定步长积分均可配合复用输出缓冲区的向量场。运行 `julia --startup-file=no --project=diffusion benchmarks/adaptive_flow.jl --stress` 可独立核对 1 万批时变振荡方程、窄脉冲和条件网络。

### Batch Z 加法注意力掩码

[Transformer](dl/OPTIMIZATION_REPORT.md) 支持用 `-Inf` 屏蔽注意力中的键。完全遮蔽的列返回零权重和零梯度。有限偏置仍影响相对权重。运行 `julia --startup-file=no --project=dl benchmarks/attention_mask.jl` 可复核三个精度的 6,144 列高精度对照。

### Batch Y 前后车间距与时距

[A* 搜索](astar/OPTIMIZATION_REPORT.md)可同时约束前车和后车，按各自跟车速度计算所需间距。`edge_clearance` 与 `path_clearance` 会报告连续时间内的最小余量、出现时刻和是否满足约束。运行 `julia --startup-file=no benchmarks/astar_optimal.jl --stress` 可对照三点插值和短时域动作穷举。

### Batch X 相对位置偏置与错位替换

[Transformer](dl/OPTIMIZATION_REPORT.md) 可按注意力头学习键与查询的相对位置偏置，默认关闭。运行 `julia --startup-file=no --project=dl examples/relative_shift.jl` 可复核[五种位置方案、三组初始化](examples/RELATIVE_SHIFT_STUDY.md)。在长度 9、10、12 的合成错位替换中，旋转和旋转加偏置均为 100%，纯偏置 99.67%，正弦加法 13.86%，无位置信号 0%。全部 45,600 次测试的缓存与完整前缀生成序列一致。

### Batch W PPO 训练与随机策略评估

[ppo_update!](rl/OPTIMIZATION_REPORT.md) 支持有效帧筛选、多轮小批次、全局梯度范数裁剪和按整批 KL 提前停止。运行 `julia --startup-file=no --project=rl examples/gridworld_ppo.jl` 可复核三个初始化的网格世界实验。三组贪心策略均从 14 个起点走出最短路径，随机策略在 16 步内到达目标的概率为 99.95%–99.96%。

### Batch V 多回合训练与交叉核验

[强化学习](rl/OPTIMIZATION_REPORT.md)和[实验模块](exp/OPTIMIZATION_REPORT.md)共用 `shared/` 下的优势估计、策略计算和分布投影。多列回合独立递推，支持无效帧和时间截断。PPO 与 GRPO 的填充位置即使含有 NaN，梯度仍为零。

```sh
julia --startup-file=no --project=rl benchmarks/rollout_consistency.jl
```

### Batch U 策略损失与网格世界训练

- [强化学习模块](rl/OPTIMIZATION_REPORT.md)统一逐样本权重、概率和回报的批次布局，修正大比率下的裁剪梯度、禁止动作熵和 C51 支撑点投影。DQN 支持单样本更新，目标网络同步先核对完整参数。
- [网格训练](examples/gridworld_dqn.jl)中，表格 Q-learning、线性 Double DQN 和三个初始化的 Dueling Double DQN 都从 14 个非终止起点走出了最短路径。56 条转移均用于训练，这是一项可枚举的数值验收。

```sh
julia --startup-file=no --project=rl examples/gridworld_dqn.jl
```

### Batch T 自由终点与定时轨迹复用

- [自由终点](traj/OPTIMIZATION_REPORT.md)可用 `PVA(p,NaN,a)` 指定位置和末加速度，或用 `PVA(p,NaN,NaN)` 只指定位置。使用默认 `SyncLimits` 同步时，可按共享时长求解自由末速度轨迹。
- `solve_totg_timed` 复用已有可行轨迹时会检查起终状态、限值和积分结果。修改过的相位与原有节点不一致时，复用、重采样和极值查询都会拒绝该输入。
- 两版 Julia 各验证了 100 万组自由终点和 1 万组恢复轨迹复用。可用 `julia --startup-file=no benchmarks/free_endpoint.jl --stress` 复测。

### Batch S 最小代价路径核验

[A*](astar/OPTIMIZATION_REPORT.md) 的 `search_path(...; optimal=true)` 在不合并相邻浮点状态的情况下，按累积代价搜索离散动作。`result.termination` 区分成功、预算用尽、搜索空间耗尽和起点问题。默认的快速搜索保留。3,000 个短时域场景中，最小代价模式与穷举一致，总扩展数约为默认方式的 3.13 倍。

```sh
julia --startup-file=no benchmarks/astar_optimal.jl --stress
```

### Batch R 旋转位置编码

- [Transformer](dl/OPTIMIZATION_REPORT.md) 支持 `TransformerConfig(rotary=true, position_gain=0)`，在每个头内旋转查询和键。默认仍用正弦加法。旋转编码适用于完整前缀、分块缓存、批量贪心和束搜索。
- [九组配对训练](examples/ROTARY_COPY_STUDY.md)使用长度 2–6 的输入训练。长度 7 和 8 上的平均整句复制准确率，正弦加法为 21.01%，纯旋转为 38.37%，两者并用为 34.79%。这是合成复制任务的结果。

```sh
julia --startup-file=no --project=dl benchmarks/transformer.jl --smoke --rotary
julia --startup-file=no --project=dl examples/rotary_copy.jl
```

### Batch Q 离线轨迹评估与训练权重

- [E2E 轨迹评估](e2e/OPTIMIZATION_REPORT.md)可用 `trajectory_errors(pred, target; valid)` 计算有效帧的平均、终点、沿轨和横轨误差。`multimodal_trajectory_metrics` 按整条轨迹选择候选，分别给出平均误差和终点误差的最优编号。
- `fpo_loss` 按样本对齐向量权重，支持三维的逐时刻权重。GRPO 归一化在大数值和相邻浮点数下仍保留组内差异。
- 旧 CARLA 实验入口优先归档仓库中的 `Manifest-v1.12.toml`。E2E 持续集成仅在导入时预编译所需依赖，保留现有锁文件。

独立验证数值和分组权重时可执行以下命令。完整 E2E 测试仍由 `full_e2e` 套件执行。

```sh
julia --startup-file=no -e 'include("e2e/trajectory_metrics.jl"); include("e2e/test_trajectory_metrics.jl")'
julia --startup-file=no --project=e2e -e 'using Statistics; include("e2e/flow_objectives.jl"); include("e2e/test_flow_objectives.jl")'
```

### Batch P 变长序列训练

- [Transformer](dl/OPTIMIZATION_REPORT.md) 的 `seq2seq_batch` 把不同长度的源序列和目标序列组装成两张矩阵。使用内置输出层时，`supervised_loss` 只对有效位置执行词表投影。114/576 个目标位置有效的 CPU 对照中，前向和反向合计分配从 161 MB 降至 70 MB。无填充时没有稳定加速。
- 填充列即使包含 NaN 也会收到零梯度。Float16 分数以 Float32 归一化和累加。非有限梯度会在优化器更新前被拒绝。
- [变长复制实验](examples/VARIABLE_COPY_STUDY.md)中，训练长度为 2 到 5，三次初始化在同长度测试上的平均整句准确率约为 99.8%。对未见长度 6，加入源端结束标记后平均准确率从 5.99% 升至 22.72%，仍不能可靠外推。

```sh
julia --startup-file=no --project=dl benchmarks/sequence_loss.jl --smoke
julia --startup-file=no --project=dl examples/variable_copy.jl
```

### Batch O 触限轨迹与跨版本回归

- [触限运动](traj/OPTIMIZATION_REPORT.md)增加单侧和双侧加速度平台、速度平台的解析候选。最早的候选越界时，后续合法的 jerk 切换仍会参与比较。
- 20,000 组已知可行输入中，相对 `c3363cd` 找回 592 组漏解，另有 2,395 组的轨迹时长缩短超过 1 微秒。两轮单线程 CPU 对照中，求解 1,024 组新旧时长匹配的输入分别加快约 77 和 83 倍。其他样本的差异和适用范围见轨迹报告。
- Julia 1.10.12 与 1.12.6 均可执行标准库版并联踝联用测试和 80 万组触限压力测试。完整项目和带绘图的轨迹环境仍按 Julia 1.12 配置。

```sh
julia --startup-file=no benchmarks/plateau_trajectory.jl --stress
julia --startup-file=no scripts/test_entry.jl ankle/test/planned_trajectory.jl
```

### Batch N 连续位置极值与电机加速度

- [轨迹极值](traj/OPTIMIZATION_REPORT.md)可用 `position_extrema(segments, weights)` 求多轴位置线性组合的最小值、最大值、全局时刻和路段。独立的 256 位精度计算核对了 2,000 组轨迹。
- [并联踝](ankle/README.md)沿连续轨迹检查挡块多边形的六个面。即使所有采样点合规，采样之间越界时 `plan.success` 也会返回 false。传动、逆解和电机导数检查仍限于采样点。
- `motor_acceleration` 和批量分析均包含传动随姿态变化产生的加速度。调用者可设各电机的角速度和角加速度阈值。单线程 CPU 上 4,096 帧速度分析的两次对照分别比 `c3363cd` 快 20.31 和 22.08 倍。

```sh
julia --startup-file=no ankle/examples/planned_trajectory.jl
julia --startup-file=no benchmarks/ankle.jl --smoke
python3 scripts/check_all.py --only traj,position_extrema,ankle,planned_ankle --jobs 4 --output /tmp/juliafun-n
```

### Batch M 多源束搜索与并联踝规划

- [多源束搜索](dl/OPTIMIZATION_REPORT.md)用 `beam_search_decode_batch(model, src; beam_size=4)` 同时处理输入矩阵的多列。每列独立保留候选和最优结束序列，返回顺序与输入一致。
- [轨迹规划](traj/OPTIMIZATION_REPORT.md)支持固定速度或固定加速度的解析解，拒绝违反单向限值的运动。`sample_trajectory` 可在同一计划上改用不同采样间隔，`max_samples` 可在分配输出前限制样本数。
- [并联踝路点示例](ankle/README.md)把 pitch/roll 轨迹规划、传动和逐帧诊断连接起来。示例覆盖规划可行且采样检查通过的轨迹，以及关节轨迹可行但电机角度超限的反例。
- [强化学习](rl/OPTIMIZATION_REPORT.md)修正多步回报抵消和折扣下溢。DQN 目标、损失及参数更新支持行向量和列向量批次，避免样本之间交叉广播。

```sh
julia --startup-file=no ankle/examples/planned_trajectory.jl
JULIA_NUM_THREADS=1 julia --startup-file=no --project=dl benchmarks/beam_decode.jl
python3 scripts/check_all.py --only planned_ankle,traj,dl,rl --jobs 4 --output /tmp/juliafun-m
```

### Batch L 批量推理与采样轨迹

- [Transformer 批量解码](dl/OPTIMIZATION_REPORT.md)支持 `greedy_decode_batch(model, src)`。输入矩阵每列是一条序列，已结束的列会退出后续计算。单线程 CPU 上 8 条输入各生成 24 个词，批量耗时中位数 167 毫秒，逐条使用相同缓存耗时 716 毫秒。
- [复制学习对照](examples/TRANSFORMER_COPY_STUDY.md)固定 400 条训练、100 条验证、125 条最终测试。验证集选中位置增益 2。在两个初始化种子下，最终测试平均整序列准确率从 82% 提高到 100%。实验仅覆盖长度 4 的 A–E 字符串，默认增益仍为 1。
- [多轴轨迹求值](traj/OPTIMIZATION_REPORT.md)在积分前校验各轴的数组长度，并在短脉冲切换处按绝对时间查询。[并联踝采样分析](ankle/README.md)可逐帧返回电机角、速度映射、杆长误差及失败原因。无效帧后会重新选择逆解分支。

以下命令可单独运行复制学习对照、批量推理基准和并联踝示例。

```sh
julia --startup-file=no --project=dl examples/transformer_copy_study.jl
OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 julia --startup-file=no --project=dl benchmarks/batch_decode.jl
julia --startup-file=no ankle/examples/trajectory.jl
```

### Batch K 增量解码与连续间距

- [Transformer 解码](dl/OPTIMIZATION_REPORT.md)默认缓存每层的键和值。`greedy_decode`、`beam_search_decode` 可用 `use_cache=false` 切回完整前缀。流式调用可先 `init_decode_cache(model, src)`，再用 `decode_step!` 传入单个词或一段前缀。
- [A* 纵向搜索](astar/OPTIMIZATION_REPORT.md)可通过 `edge_feasible` 检查相邻节点之间的最小间距。事后用 `path_yields_to(...; continuous=true)` 按相同规则核对。默认仍按节点采样。
- [自行车椭圆约束](bicycle/OPTIMIZATION_REPORT.md)改用相对中心的局部坐标。带偏移和无偏移的约束都能保留大坐标附近的小距离，并减少半轴平方引起的梯度溢出。

以下两条命令使用 `dl` 环境。第一条训练一个小型序列复制模型，比较留出样本上的生成结果。第二条比较缓存开关的逐步输出、时间与分配字节，可追加 `--smoke` 快速检查。

```sh
julia --startup-file=no --project=dl examples/transformer_copy.jl
OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 julia --startup-file=no --project=dl benchmarks/transformer.jl
```

### Batch J 定时轨迹与训练计算

- `solve_totg_timed` 可以按指定时间求解运动中的起点和终点。`topico` 支持每根轴、每个路点独立选择等待、追赶和可调整的速度、加速度及 jerk 限值。见[轨迹报告](traj/OPTIMIZATION_REPORT.md)。
- `brake_to_feasible` 先纠正超限加速度，再按需要增加匀加速度段。它返回恢复后的状态。初始状态已越界时，恢复段也可能越界，使用前可用 `feasibility_code` 检查恢复结果。
- [Transformer](dl/OPTIMIZATION_REPORT.md) 修正全遮蔽查询的注意力与梯度。[Diffusion](diffusion/OPTIMIZATION_REPORT.md) 增加 tanh 的正确反传。[实验模块](exp/OPTIMIZATION_REPORT.md) 区分终止和时间截断，处理填充数据并保留大数附近的优势差异。

定时轨迹的独立检查可运行 `julia --startup-file=no --project=traj benchmarks/timed_trajectory.jl`，快速复核可加 `--smoke`。这组固定种子实验覆盖 3,000 条定时轨迹、5,000 个脉冲切换案例、10,000 个初态恢复案例和 10,000 组非对称限值。结果只适用于该批样本，未证明全局最优。

### Batch I 规划与数值升级

- `solve_intercept` 先在移动坐标系里求解，再回到世界坐标系检查整条轨迹。新增的 6,000 个固定种子样本中，旧版未找到解的 2,999 个样本现在都通过了独立积分核验。加速目标还逐项对照了已知可行轨迹的时长。详见[轨迹报告](traj/OPTIMIZATION_REPORT.md)。
- `topico` 的各轴位置、速度和加速度共用一条时间轴，包含所有相位边界。移动路点返回世界坐标。A* 在目标判断前校验起点，并检查常加速度步内的最低位置。
- 强化学习优势标准化保留大偏移下的相邻浮点差异。并联踝正解会检查最后一次 Newton 更新是否已收敛。

单独复核拦截结果可运行 `julia --startup-file=no --project=traj benchmarks/intercept.jl`，追加 `--smoke` 可先检查 100 个样本。

### 以往升级

数值修复覆盖整数路点溢出、极端尺度几何、低精度激活函数、单样本标准化、大权重随机采样、轨迹段内速度峰值、平滑正则反传和终止状态的 bootstrap 屏蔽。优化器及参数拷贝会先校验完整结构再写入。CARLA 证据校验在 `python -O` 下继续生效，并拒绝非有限天气读回值。具体改动记录见 [升级记录](UPGRADE_ROUNDS.md)。优先经验回放的三组性能对照可用 `julia --startup-file=no --project=rl benchmarks/replay.jl` 复测；Adam 重置对照为 `julia --startup-file=no --project=diffusion benchmarks/adam_reset.jl`。两者均可追加 `--smoke` 快速检查输出一致性。

Batch H 修正了一批“报告成功但结果错误”的问题，每项都有在旧版本上先失败的回归测试：
- **A\***：边界状态被舍入误差剪掉，例如 `t_step=0.2` 永远到不了时间终点；起始时间不在格点上时，两个时间层被合成一格。
- **TOTG**：负方向移动的 Newton 钉错了限值面，镜像问题慢 24%；SyncPhase 和遇到阻塞区间的 SyncLimits 返回错误时长，却标记为可行；拦截会提前到达。
- **RL**：ACER 梯度方向错误；DDPG 目标变成 batch×batch 矩阵。
- **dl / exp**：束搜索会丢掉更好的已完成假设；C51 拒绝常见的 Float32 支撑；SumTree 采样会落进空叶子。
- **E2E**：车辆静止时误差分解随场景旋转而变；GRPO 对常数组给出伪优势。

性能方面，下列三项都先校验与旧实现结果一致再计时，可追加 `--smoke` 快速检查：
- A\* 搜索（`--project=astar benchmarks/astar_search.jl`）快 3.2–5.0×；
- TOTG Newton 内环（`--project=traj benchmarks/totg.jl`）快 1.5×，分配少 7×；
- 贪心解码（`--project=dl benchmarks/transformer.jl`）快 1.5×。

保留的 Pluto 文件及环境见 [现存 notebook 索引](docs/NOTEBOOKS.md)。[原始审计](docs/AUDIT.md) 记录 `39e798b` 在旧main基线上的结果；[master整合说明](docs/MASTER_INTEGRATION.md) 记录目录迁移、兼容处理和本次发布验证。历史基准可用 `julia --project=core benchmarks/sampler.jl` / `benchmarks/regressions.jl` 运行，需完整Git历史；它们不代表现役master规划器的性能。

</details>

## Bicycle trajectory optimization

Experimental bicycle trajectory optimization and geometric constraints built on
Altro.jl and TrajectoryOptimization.jl. The checked-in manifest and project
compatibility target Julia 1.12.

Bicycle sources live in [`bicycle/`](bicycle/) as module `JuliaFunBicycle`
(see [`bicycle/OPTIMIZATION_REPORT.md`](bicycle/OPTIMIZATION_REPORT.md)).

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --compiled-modules=existing --project=. bicycle/bicycle_final_test.jl
```

The bicycle suite is headless and checks dynamics, analytic constraint Jacobians
against finite differences, custom state-index handling, and invalid geometry
inputs. `--compiled-modules=existing` avoids repeated failed precompilation
attempts from the current RobotDynamics/Altro release line on Julia 1.12; their
source modules still load and the test suite runs normally.

Interactive plotting:

```bash
julia --project=. -e '
  include("bicycle/bicycle_final.jl"); using .JuliaFunBicycle
  include("bicycle/viz.jl"); loop_for_display()'
```

## TOTG / TOPICO

Jerk-limited time-optimal trajectories live in [`traj/`](traj/) as module
`JuliaFunTraj`, aligned with Ruckig / TopiCo practice (limit-scaled timed sync,
brake pre-phase, partial targets — see
[`traj/OPTIMIZATION_REPORT.md`](traj/OPTIMIZATION_REPORT.md)).

```bash
julia --project=traj -e 'using Pkg; Pkg.instantiate()'
julia --project=traj traj/traj_final_test.jl
```

Plots from the traj test suite are written to `traj/plots/`.

## A* longitudinal search

Jerk-limited longitudinal A* lives in [`astar/`](astar/) as module
`JuliaFunAStar` (see [`astar/OPTIMIZATION_REPORT.md`](astar/OPTIMIZATION_REPORT.md)).
Fancy scenario plots from the test suite land in `astar/plots/`.

```bash
julia --project=astar -e 'using Pkg; Pkg.instantiate()'
julia --project=astar astar/astar_final_test.jl
```

## Time embedding

Sinusoidal time embeddings live in [`embedding/`](embedding/) as module
`JuliaFunEmbedding`
(see [`embedding/OPTIMIZATION_REPORT.md`](embedding/OPTIMIZATION_REPORT.md)).

```bash
julia --project=embedding embedding/embedding_final_test.jl
```

## Diffusion / rectified flow

Pure rectified-flow kernels live in [`diffusion/diffusion_final.jl`](diffusion/diffusion_final.jl)
(see [`diffusion/OPTIMIZATION_REPORT.md`](diffusion/OPTIMIZATION_REPORT.md)).
Pluto train/sample notebooks remain for interactive GPU work.

```bash
julia --project=diffusion diffusion/diffusion_final_test.jl
```

Extracted-module smoke (no Altro; CPU Flux/Lux OK):

```bash
julia --startup-file=no run_module_tests.jl
```

Runs `astar`, `embedding`, `diffusion`, `traj`, `rl`, `dl`, and `exp`. Bicycle still
needs `--compiled-modules=existing` (see above). E2E stays separate (heavier Flux
graph).

## E2E 跟车 / 变道

共享 BEV 主干和动作快路径在 [`e2e/e2e_final.jl`](e2e/e2e_final.jl)。原有绘图入口只过拟合
四条合成场景（两条跟车、左变道、右变道），再把推理轨迹画出来：

```bash
julia --project=e2e -e 'using Pkg; Pkg.instantiate()'
julia --project=e2e e2e/run_drive.jl
```

静态图写到 `e2e/plots/follow_lanechange.png`，动画写到 `e2e/plots/follow_lanechange.gif`。测试：

```bash
julia --project=e2e e2e/all_tests.jl
```

新增无绘图库的训练、保存和推理示例：

```sh
julia --startup-file=no --project=e2e e2e/run_offline.jl --steps 1200
julia --startup-file=no --project=e2e e2e/run_offline.jl --checkpoint e2e/artifacts/offline/policy.jls --output e2e/artifacts/inference
julia --startup-file=no --project=e2e benchmarks/e2e_training.jl
```

它复用现有 `ActionDecoder` 和路线编码器，仅训练动作残差，输入是明确标注的二维几何合成观测，没有伪造相机数据。每步重新观测、推理并执行首动作；训练/测试场景分离，逐例 CSV 和汇总 TOML 保留路线、简化停车、障碍前停止的独立分母及全部失败。默认输出在 `e2e/artifacts/`，Julia checkpoint 仅加载自己生成且版本兼容的文件。

[阶段报告](docs/E2E_STAGE2.md)记录时序/NaN/初始速度修复、复现结果和官方行为对标依据；[模拟合同](docs/E2E_OFFLINE.md)定义动力学、约束和计分。上述几何模块使用二维合成状态；CARLA视觉闭环入口见下节。这是面向FSD14公开行为能力的独立研究实现，未复刻Tesla模型，尚无动态交通、找空位或倒车泊车能力。

## CARLA 图像策略接入

用户选择的下一阶段主路线为官方 CARLA 0.9.16 Python API、独立 sidecar 和 Julia CNN。策略只读取前视 RGB 与自车速度；reset/step、固定步长、frame ID 对齐、控制包络、teacher 数据隔离和清理接口见 [CARLA 接入说明](docs/CARLA_INTEGRATION.md)。

```sh
julia --project=e2e e2e/run_carla.jl --mode preflight --client-path ../carla-client
python3 -m unittest discover -s e2e/carla -p 'test_*.py'
julia --project=e2e e2e/carla_bridge_test.jl
```

已在官方固定digest的CARLA0.9.16镜像上实际跑通图像→Julia CNN→控制→新图像，完成真实渲染数据训练。恢复训练后验证2/2；保留起点测试正常图像3/4、黑屏0/4、冻结0/4、打乱3/4，全部失败保留。判定仅为60m车道生存，不是路线导航或FSD能力；打乱结果也不支持可靠空间感知结论。实测视频、checkpoint、限制与单命令演示/实验见[实际运行报告](docs/CARLA_RUNTIME_PROOF.md)。


## CARLA 严格视觉路线研究

真实RGB→Julia CNN→车辆控制→新RGB的路线实验见[运行与验收合同](docs/CARLA_ROUTE_STAGE.md)。新增按地图/道路隔离、导航条件、静态障碍停车、严格路线终点判定及固定控制/速度-only/图像消融；旧[车道生存结果](docs/CARLA_RUNTIME_PROOF.md)采用里程判据，不能当作导航能力证据。新实验只本地保存录像，不涉及实车。


## 单道路图像纠偏

[单道路恢复合同与结果](docs/CARLA_RECOVERY_STAGE.md)在固定Town01路段实际验证RGB→Julia策略→执行器→新RGB反馈，并比较黑屏/冻结/空间打乱和简单控制；它不代表跨道路或FSD能力。已安装官方CARLA镜像、wheel和Julia环境后：

```sh
python3 e2e/carla/recovery_experiment.py --client-path ../carla-client --road-catalog e2e/carla/scenarios/recovery-road.json --output ../carla-recovery-evidence/reproduce
```

输出目录必须为空；全部录像只本地保存。按冻结合同，验证未达7/7时最多再做一轮训练场景DAgger/训练，仍失败则不运行新保留集。


## 未见道路与弯道研究

[道路迁移合同与失败分析](docs/CARLA_ROAD_STAGE.md)保留单道路成功baseline，增加实际地图道路/出口隔离、曲线teacher几何修正、非路口lane-invasion失败、有限多道路训练和DAgger。当前两轮验证1/6、0/6，未运行新保留集，不能宣称泛化提升；候选模型不替代已通过的单道路版本。全部新录像/权重只在本地保存。


### CARLA 受控迁移诊断

[诊断合同与实测结果](docs/CARLA_TRANSFER_DIAGNOSIS.md)：803对严格状态匹配的天气帧显示视觉外观敏感性；匹配批次/曝光的两臂12epoch训练后，颜色增强与继续训练control在新种子验证均1/6，未优于speed-only。未达到泛化或视觉收益门槛，保留测试未运行，成功单道路模型未替换。提供有界复现脚本与本地证据，新权重/数据/录像不进入Git。


### CARLA 监督与执行器契约

[契约、诊断与失败结果](docs/CARLA_CONTROL_CONTRACT.md)：明确区分raw/static desired、限幅teacher建议与实际提交动作，collect-only只读查询及双标签数据审计。反事实和真实learner数据确认部分标签依赖控制器记忆；匹配两臂16epoch后新种子验证均1/6，未获得desired监督收益，左右弯仍失败。1179项本地回归、5项真实检查通过；新权重、数据、视频仅本地，成功单道路模型不替换。

### CARLA 训练道路弯道与空间偏置

[冻结合同与实测结果](docs/CARLA_SPATIAL_STAGE.md)：先确认训练道路已见天气下的闭环失败，再用相同1306帧/初始化/336批次比较普通CNN与固定上部特征门控。78例开发评测中正常图像原模型1/6、raw2/6、gated1/6，右弯均0/3，图像消融和简单控制均0/6。门控未带来收益，未达到稳定左右弯门槛，按预算停止，没有运行保留集或替换单道路模型。1197项本地回归与5项真实检查通过；数据、checkpoint和82段录像仅本地。

### CARLA 右弯逐帧诊断

[分叉证据与固定预处理对照](docs/CARLA_RIGHT_CURVE_STAGE.md)：真实4例诊断排查符号、标签时序、控制饱和与姿态覆盖，312对几何/速度一致图像显示外观敏感性。固定逐帧对比度归一化与raw共用1306帧、初始化和336批次；新78例开发评测两臂均1/6，右弯仍0/3，未获得闭环收益。保留失败记录、实际网络张量哈希与本地录像；不默认采用候选，不追加训练或运行保留集。

### CARLA 开环重放与反馈对照

[重放、录制动作和教师脉冲证据](docs/CARLA_FEEDBACK_STAGE.md)：2552个旧/新记录帧离线与在线动作完全一致。18例冻结模型诊断中纯视觉正常0/2、全教师2/2、短教师介入1/2；辅助结果不计视觉成功。相同控制精确复现二维轨迹，却未复现相机像素，因而不能用同seed假定观测相同。记录单帧偏差、提交与下一响应，未识别唯一根因，不训练或扩大预处理搜索，录像仅本地。


### CARLA 相机重复性审计

[冻结合同与真实结果](docs/CARLA_CAMERA_STAGE.md)：24例录制控制诊断确认车辆/相机完整3D、控制和相对帧时间匹配，但默认、无云、关闭后处理及组合配置均未达到预定像素/近似重复门槛。1632次原始捕获把变化定位到传感器BGRA层，960帧固定输入的离线/在线动作完全一致。绝对时钟与引擎渲染历史仍未控制，未识别唯一根因；没有训练、驾驶收益或泛化结论，正式默认配置不变。提供实时诊断和只读核验入口，视频、数据和权重仍仅本地。


### 固定输入的视觉敏感性

[诊断合同与结果](docs/CARLA_SENSITIVITY_STAGE.md)：冻结960张已使用的开发图像，8640次离线前向验证固定输入输出一致，并量化区域替换、遮挡和teacher目标误差。左右各26个移动状态的稳定预测偏差均大于观察到的重复波动，上部遮挡左改善却右恶化。未找到合理的新学习候选，未训练或运行新闭环/保留测试；离线分析不计驾驶收益，全部旧证据及成功模型保留。


### 最小训练拟合验收

[原训练路径审计与结果](docs/CARLA_MINIMAL_FIT_STAGE.md)：8张旧TRAIN左右弯/恢复图像，单帧、单侧4帧和双侧8帧均按预注册总体标准在11–15次更新后达标，数值梯度、原Adam路径、CNN更新及5次checkpoint重载检查通过。双侧模型左分项MAE=.00588仍高于.005，未追加更新。结果仅支持已见小样本可拟合性，不能当作泛化或驾驶成功；未改架构/损失/预处理，模型仅诊断本地保存。


### 样本规模与开发差距

[嵌套8/32/128/512诊断](docs/CARLA_SAMPLE_SCALE_STAGE.md)：固定原架构同一随机初始化，按episode隔离96帧开发且输入hash无交叉。8帧训练联合达标，32帧转向已拟合但drive未达标，128/512在800更新预算内仍有训练误差；开发四层均失败。报告逐侧/恢复状态、样本构成与真实曝光，不把有限预算失败等同容量限制；未运行CARLA/保留测试或替换成功模型。

[固定唯一图像池的恢复采样对照](docs/CARLA_RECOVERY_RATIO_STAGE.md)：同128张TRAIN图像、初始化与每臂800更新，仅将恢复曝光从12.5%提高至37.5%。恢复图像只有16张、来自左右各1条相关rollout；重复曝光不增加独立数据。开发左恢复MAE下降55.1%，右只下降5.8%，且左反号0→6，预注册收益门槛失败。新增显式采样与曝光账本、默认trainer兼容测试，保留逐例失败；没有新采集、闭环、保留测试或成功模型替换。

[独立恢复状态来源对照](docs/CARLA_RECOVERY_DIVERSITY_STAGE.md)：真实CARLA左右各6次独立重置，共884张RGB及完整标签/控制账本；同128张训练图像总量、37.5%恢复曝光、各800更新，比较旧2条与新12条episode来源。新臂右恢复开发MAE下降19.7%，左未改善，右恢复反号18/24→20/24，验收失败；状态/光照残余混杂已量化，不能单归因episode多样性。按门槛未启动新模型闭环或保留测试，成功模型不变，新增空间监控采样峰值约141MiB，资源已清理。

[右恢复反号案例审计](docs/CARLA_SIGN_AUDIT.md)：冻结旧开发48帧及同两episode的106连续源帧，只读复现18/24→20/24。新增2例是小幅原始预测反号，不能当实际执行风险增加；共同18例仍为持续39帧的大幅desired偏差。二维teacher符号自洽，但物理因果未验证；新训练选择同时减少了负纠偏覆盖，最近邻与上下文反事实不能唯一定位原因。807项相关回归通过，不采集、训练、启动CARLA或改写旧结果。

[合法TRAIN匹配可行性](docs/CARLA_TRAIN_SUPPORT.md)：库存1730张唯一图像、18个episode，移动1475帧；冻结目标符号、状态/幅度硬容差及至少3新episode后，固定8锚点state最大匹配左0/8、右3/8，加入天气期望约束两侧0/8，有上界证书。未放宽阈值或重复帧凑齐，未生成完整训练对照；缺口及有界采集草案仅本地，601项相关回归通过，无训练、策略前向或仿真启动。

[定向TRAIN采集与完整匹配](docs/CARLA_DIRECTED_SUPPORT.md)：按原草案左右各3次真实独立reset，398个带标签源帧与566次相机捕获，原生时序/控制/3D证据审计通过。未改变冻结容差，一次匹配后state与期望天气层均每侧8/8、覆盖3条新episode，已冻结128张/臂清单。采集没有恢复成功；这是可比数据准备，不是学习或驾驶改善。832项相关回归通过，不训练、不运行保留集，数据与成功模型只保留本地。

[冻结匹配来源的学习对照](docs/CARLA_MATCHED_FIT.md)：使用既有128张/臂清单、共同112教师和16不同恢复图像，同初始化/37.5%恢复曝光、各800更新。开发左MAE下降48%，但右负纠偏仅改善5.65%、最大误差略增，18/18仍明显反号，离线验收失败。847项回归通过；未启动新闭环/保留集或替换成功模型，无新采集、推送和上传。

[固定checkpoint负纠偏梯度审计](docs/CARLA_GRADIENT_AUDIT.md)：TRAIN右负7张/臂反号0，开发另外18张仍18/18明显反号。84前向、60梯度和6个独立新Adam单步表明：终点TRAIN该组与总梯度同向，部分组有局部冲突，有限步又明显偏离一阶预测；原优化器未保存，不能据此重建历史或宣称唯一根因。数值/归约核验通过，无新采集、训练策略、CARLA、保留测试或模型替换。

[负纠偏视觉与状态覆盖审计](docs/CARLA_VISUAL_COVERAGE.md)：固定240输入/两个checkpoint，4次批推理、14距离矩阵、8704特征近邻和1728状态查询。开发右负18帧在原状态容差下旧0/18、新2/18覆盖，加入目标后均0；原像素及所有隐藏层最近TRAIN邻居均为正号teacher。但左侧控制24帧虽低覆盖仍不反号，深层距离也未统一超阈值，故不认定唯一根因。只读完成，无梯度、训练、采集、CARLA或保留测试，原模型不变。

[固定天气右弯状态假设探针](docs/CARLA_STATE_PROBE.md)：12次独立reset、教师实际驾驶、两个冻结模型影子推理，777源观察/1125真实捕获，原生与重放核验通过。主要前10帧的速度全未达预设2.75m/s下限，且早/后段航向配对失败，结论为目标覆盖不足；未用次要低速预测替代主要验收，没有驾驶能力或唯一因果结论。不追加reset、训练或替换模型，数据仅本地。

[实测状态就绪校准](docs/CARLA_READY_CALIBRATION.md)：增加实测速度/完整姿态/路线状态门槛、不可退还的准备tick预算和原生控制读回。4次真实reset、64个准备tick、176次捕获中，自然滚入均在固定第16tick截止时仅2.294m/s，未达到2.75m/s；因此未重定位、未加载模型、未启动12条复测。原生/就绪重放及903项相关回归通过不等于校准或驾驶成功，原失败轮和成功模型均保留。

[准备时间v2](docs/CARLA_READY_TIME_V2.md)单独将准备上限扩到32tick，4/4在25tick实测就绪，原门槛不变。[12条件复测](docs/CARLA_READY_RETEST.md)全部就绪且配对通过，但负目标联合窗口仍不足3帧/例，未强行判定假设。[实际Julia策略控车](docs/CARLA_READY_POLICY.md)完成24个配对正常/消融/简单控制reset：左右正常各0/2，未通过开发门槛；真实图像、模型输出、实际控制与新帧反馈核验通过不代表学会弯道。未训练、推送或上传，旧成功模型保留。

### 已见道路的左右弯视觉闭环

[最新实测与单命令本地演示](docs/CARLA_CENTER_CLOSED_LOOP.md)：修复准备落点和初始控制历史后，完成真实teacher示范、策略状态采集及有限匹配训练。冻结模型在首次新起点测试正常RGB左6/6、右6/6，零碰撞/压线/超时；黑屏、冻结、空间打乱、speed-only和固定控制均为每侧0/6，全部失败保留。72次测试原生帧/实际控制和网络输入重放核验通过。这限定于已见Town01道路两方向、固定天气空车流、低速小扰动，不代表跨道路泛化或FSD能力；两训练臂开发均6/6，未证明learner-state数据优于教师对照。旧失败结果和9/9成功模型保持，视频、数据和权重仅本地。

[冻结权重的训练未见道路评测](docs/CARLA_UNSEEN_ROADS.md)：审计随机初始化至当前权重的TRAIN路线仅road3/13/15，另在road14左右弯、road12双向直道评估（含出口7/8，与TRAIN无交叉，历史研究暴露已披露）。教师4/4严格完成，冻结策略8次全就绪却0/8：7次压线、1次超时；没有训练或追加采集。补上缺失输入/陈旧相机故障的全刹车请求及锁存、协议单元测试，未把命令提交当物理停车验收。旧12/12模型/测试保持，当前评测数据不转TRAIN，全部失败与视频仅本地。

[多道路学习与物理停车实测](docs/CARLA_MULTIROAD_RESULTS.md)：修复CARLA sticky客户端缓存导致急刹漏发，原条件复测4/4实际停车（0.667–0.714米），故障锁存与显式恢复通过。多道路候选与原数据对照各512唯一TRAIN图像、800匹配更新；独立Town02实控分别1/8与0/8，左右弯均未通过，未运行后续消融或未来测试。旧成功模型不替换，全部失败、数据、权重及16段录像仅本地。

[跨路失败的离线可辨识性审计](docs/CARLA_IDENTIFIABILITY.md)：1256固定记录、3冻结模型确认标签与输入重放一致；command全2只覆盖当前车道跟随，未证明导航选择能力。发现跨地图4个天气默认字段未受固定seed控制，新增显式14字段天气契约及回归。早期教师状态已存在偏差，未识别唯一根因；零训练/新增仿真，旧成绩与模型不变。

[8次完整天气配对实测](docs/CARLA_WEATHER_PAIR_RESULTS.md)：14字段逐帧读回差0、初态配对全过，教师20步短窗口均无碰撞压线，三冻结模型仅影子推理。对齐后候选左误差小幅下降、右回退，预注册结论混合/不确定；不支持天气对齐单独解决跨路失败，未验证新模型闭环成功，未训练或改旧分数。两启动容器已释放，全部证据仅本地。

[纯离线状态/目标匹配](docs/CARLA_STATE_SUPPORT_RESULTS.md)：原容差一次匹配左20/20、右12/20，近似状态/目标及完整天气匹配后，两左DEV误差仍较训练来源窗口高.0329/.0463；右8帧缺曲率支持。仅20个来源参考帧，不代表完整优化512帧覆盖；模型未运行、未训练或仿真，下一步先用实际512清单缓存核实这一边界。

[完整实际优化512帧复核](docs/CARLA_ACTUAL_TRAIN_SUPPORT_RESULTS.md)：逐帧谱系和1600条批次hash重放证实各100曝光，缓存与训练末预测一致。原查询/容差下左20/20、右10/20匹配，左残余差距仍在；右是联合状态覆盖缺口，部分缺口已有未优化合法来源可复用。不支持盲目补采或称唯一表征根因；无训练、仿真或新网络前向，下一混合纵向控制对照只提案未执行。

[8次纵向控制配对DEV诊断](docs/CARLA_SPEED_CONTROL_RESULTS.md)：冻结相同神经转向，原神经纵向与仅用实测速率的3m/s调速器均0/4严格成功，全部压线终止。速度MAE仅改善7.46%，未达预注册30%门槛，不能排除其他纵向方案，也没有混合驾驶升级。8/8就绪、4/4初态配对和14字段天气读回通过；219次真实控车与离线重放一致，所有失败保留，未训练、未运行未来测试，资源已清理。

[短因果RGB历史匹配实验](docs/CARLA_CAUSAL_HISTORY_RESULTS.md)：同参数量9通道CNN，512固定当前TRAIN/16episode，对比重复当前帧与真实前两帧；各800匹配更新、51200曝光，完整原始帧/时序/无泄漏和552窗口重放通过。既有DEV左误差下降14.6%未达门槛，右回退4.6%，两侧均不合格，未启动新CARLA控车或未来测试，不能声称闭环改善。原9/9、12/12及其接口保持不变。

## Desktop visual providers

[`waterlily/`](waterlily/README.md) contains the WaterLily simulations and worker
extracted from JWM, with the original package identity and effect switches.
[`desktop_visual/`](desktop_visual/README.md) is the independent Julia producer
SDK for the versioned, input-free desktop rendering extension protocol; it has
no WaterLily dependency. See the provider guide for legacy compatibility and
the new `--transport desktop-visual` mode.


## G1 并联踝技术分享

新增 [`ankle/parallel_ankle.jl`](ankle/parallel_ankle.jl) Pluto notebook：真实 G1 推杆几何、解析逆解、局部正解、传动 Jacobian、力矩与反射惯量、交互投影机构与工作空间。仅依赖 Julia 标准库，数值回归命令：`julia --startup-file=no ankle/test/runtests.jl`。模型来源、MuJoCo 可选验证及限制见 [`ankle/README.md`](ankle/README.md)。
