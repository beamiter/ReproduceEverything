# SuperVisualMimic.jl

用 Julia 复现 [SuperVisualMimic](https://supervisualmimic.github.io/) 的 G1 视觉跑酷策略、MuJoCo 闭环和基于世界模型的联合训练。下面这帧取自本地仿真。右上角显示策略在这一步收到的延迟深度图。

![Unitree G1 撑越 76 厘米高的箱子，右上角为延迟深度图](results/dash.png)

部署使用[官网公开的 seed-2 视觉权重](https://github.com/SuperVisualMimic/supervisualmimic.github.io/tree/6097b0c1c79d595d81f4466935e57253b1bb2411/web_demo)，训练按[官方源码](https://github.com/SuperVisualMimic/SuperVisualMimic/tree/cf889b3f23abd894812b4dd0877268d08aa7a052)的 `ours` 和 `no-tracker` 实现。两条路径独立。公开 ONNX 只含部署所需的视觉网络、历史归一化和解码器。训练从随机参数开始。官网权重和从头训练的结果分别列出。

## 运行官方策略

在完整仓库中执行以下命令。使用 Julia 1.12，实测 1.12.6。物理仿真限定 Linux x86-64，直接调用 MuJoCo 3.16.0。神经网络前向、反向、相机与控制器用 Julia 运行，运行时不需要 Python、ONNX Runtime 或 CUDA。

```bash
cd supervisualmimic
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/download.jl
julia --project=. scripts/verify.jl
julia --project=. scripts/evaluate.jl
```

最后一条命令跑单条低台阶路线并写入 `runs/results.json`。下载器固定官网版本，校验压缩文件及解包结果的 SHA-256。它从官方 wheel 中只提取 MuJoCo 动态库与许可。默认资源路径为 `assets/`，可设置 `SVM_ROOT`。本地镜像 `SVM_ASSET_MIRROR` 可放原始 gzip、JSON、名为 `mujoco.whl` 的安装包及两个数据归档。

```bash
# 参数依次为路线、控制模式、输出路径、相机延迟种子
julia --project=. scripts/evaluate.jl course__269_lowroll90-highclimb-lowclimb58 commander runs/roll.json 1
julia -t 2 --project=. scripts/evaluate.jl singles commander runs/singles.json 1
julia -t 2 --project=. scripts/evaluate.jl courses commander runs/courses.json 1
julia -t 2 --project=. scripts/evaluate.jl obstacles clock runs/clock.json 1

# 导出两条实际闭环回放。需要 libcairo.so.2 和支持 libx264 的 FFmpeg
julia --project=. scripts/film.jl runs/vault.mp4 1.0
julia --project=. scripts/film.jl runs/recovery.mp4 0.5
julia --project=. scripts/report.jl results runs/report.html runs/vault.mp4 runs/recovery.mp4
```

- `singles` 和 `courses` 分别选一个障碍及多个障碍，`obstacles` 选全部 185 条障碍路线，`all` 另含 111 条无障碍路线。
- `commander` 根据位置、航向和路径进度发指令。第 269 号路线沿用网页的专用翻滚提示和回正逻辑。它会在指定位置发出向后指令。路线由外部控制器引导，策略根据深度图决定关节动作。
- `clock` 按参考时间发出录制指令。两者只用初始位姿和速度重置模型，之后每一步都由仿真得到当前状态。
- 评测采用官网演示的干净相机、机器人胶囊遮挡、60 或 80 ms 随机延迟及保留地形变体 8。每条路线独立重置延迟种子。此处种子 1 控制延迟，与权重的训练种子无关。

### 推理接口

```julia
using SuperVisualMimic
tables = load_tables()
p = Player()
try
    clip = first(tables.courses)
    reset!(p, clip; seed=1)
    action = step!(p, 6)  # 0 起算的 run forward
    @show length(action) sim_state(p.sim).qpos[1:3]
    @show play!(p, tables, clip; mode=:commander)
finally
    close(p)
end
```

单独推理用 `policy_action(policy, history, depth, command)`。历史是 93×10 的矩阵，最新帧在最后一列。每帧依次包含投影重力、陀螺仪、29 个相对关节角、29 个关节速度和 29 个上次动作。深度图为宽 87、高 58 的逐行向量，沿光轴测距并将 0.3–3 米缩放到 [−0.5, 0.5]。相机装在躯干，向下俯视 27°。方向输入是 15 维独热指令。三层卷积得到 128 维投影特征，编码成 32 维有界隐变量，与历史一起解码为 29 个动作。通过元数据中的偏置、缩放和执行器索引转换为目标角度，每个控制周期运行 4 个 5 ms 物理步。

## 从零训练站立和前进

这一组实验先解决 G1 在平地上的平衡。它使用单独的本体反馈控制器，支持站立 `0` 和前进 `1`。没有加载预训练策略。部署时只读取当前传感器和指令。世界模型和视觉跑酷训练仍沿用下文的实现。完整测量和局限见[平衡实验记录](results/balance/README.md)。

完成上面的依赖安装和资源下载后，可直接加载仓库内的[步态参数](results/balance/gait.json)。快速检查用官网路线的舍入初态，移除箱体，独立跑 10 秒站立和 8 秒走停。不需要 PHP5 数据集。

```bash
julia --project=. scripts/demo_balance.jl
```

从头训练时，第一条脚本下载 PHP5。随后在真实 MuJoCo 仿真中拟合站立反馈和步态，最后沿基础策略生成的步态轨迹拟合周期 LQR 和落地反馈。最后一步也可以直接使用仓库中的 `results/balance/gait.json` 作为输入。训练目录应为空，LQR 输出选择新文件。只加载可信来源的 Julia 序列化文件。

```bash
julia --project=. scripts/download.jl php5
julia -t 3 --project=. scripts/train_balance.jl runs/balance
julia --project=. scripts/fit_gait_stop.jl runs/balance/gait.json runs/balance/gait-lqr.jls
julia --project=. scripts/demo_balance.jl runs/balance/gait-lqr.jls

# 标准测试、连续走停与侧向扰动、随机停止时刻。末尾参数是种子数
julia -t 2 --project=. scripts/balance_eval.jl runs/balance/gait-lqr.jls runs/balance/check.json 11
julia -t 2 --project=. scripts/balance_stress.jl runs/balance/gait-lqr.jls runs/balance/stress.json 11
julia -t 2 --project=. scripts/balance_timing.jl runs/balance/gait-lqr.jls runs/balance/timing.json 11

# 把上次训练的 30 轮视觉权重和本轮策略放在同一初态下录制
# 需要 libcairo.so.2、FFmpeg 的 libx264 编码器和 Noto Sans CJK SC
julia --project=. scripts/film_balance.jl runs/php5/vision.jls runs/balance/gait-lqr.jls runs/balance.mp4
```

训练脚本还会保留 `standing.jls`、`nominal.jls` 和每五代的 `robust-*.jls`。三个评测脚本都接受 `gait.json` 或可信的 `.jls`。部署时给每个机器人单独创建 `Player(;policy=load_gait(path))`，或通过 `Serialization.deserialize` 加载 LQR。每次重置会清空步态相位和观测器状态。控制周期为 20 ms，按当前指令调用 `step!(player,command)`。直接处理传感器时，可调用 `gait_action!(policy,obs,command)`，输入与 `proprioception` 一致的 93 维读数，返回 29 维原始动作，开始新回合前调用 `reset!(policy)`。

### 随机停步后重新起步与长走航向校正

`RecoveryGait` 沿用周期 LQR。它在制动完成后的下一次前进中，对前 36 步的腿部关节目标增加拟合的偏移。重启不额外等待。连续直行时，控制器用投影重力和陀螺估算相对航向，每个完整步态周期更新一次髋关节校正。控制器只接收本体读数和当前指令。详见[与原 LQR 的逐局对照](results/balance/recovery/README.md)。

使用上文生成的 `runs/balance/gait-lqr.jls`。以下两种方式任选一种。第一种加载已训练的 36 个参数，并核对基础权重的 SHA-256。第二种从 PHP5 训练起点实际采集制动后状态并重新训练，适用于重新拟合的基础权重。请给每次运行使用不同的空目录。

```bash
julia --project=. scripts/fit_recovery.jl runs/balance/gait-lqr.jls runs/recovery results/balance/recovery/parameters.json
julia -t 3 --project=. scripts/fit_recovery.jl runs/balance/gait-lqr.jls runs/retrained
```

从训练目录或运行包加载 `gait.jls`，用 `Player(;policy=deserialize(path))` 创建机器人。每个机器人拥有独立的反馈状态。每次新回合调用 `reset!(player,start)`，同一回合的走停切换只需调用 `step!(player,0)` 和 `step!(player,1)`。手动重置会清除之前的航向估计和重启标记。

```bash
julia --project=. scripts/demo_balance.jl runs/recovery/gait.jls
julia -t 3 --project=. scripts/balance_timing.jl runs/recovery/gait.jls runs/recovery/timing.json 21
julia -t 3 --project=. scripts/balance_stress.jl runs/recovery/gait.jls runs/recovery/stress.json 11
julia -t 3 --project=. scripts/balance_eval.jl runs/recovery/gait.jls runs/recovery/balance.json 11
julia -t 2 --project=. scripts/balance_endurance.jl runs/recovery/gait.jls runs/recovery/endurance.json 11
julia -t 2 --project=. scripts/balance_endurance.jl runs/balance/gait-lqr.jls runs/recovery/previous-endurance.json 11
julia --project=. scripts/film_endurance.jl runs/balance/gait-lqr.jls runs/recovery/gait.jls runs/recovery/comparison.mp4 4 2
```

可用 `julia --project=. scripts/compare_recovery.jl` 离线校验并汇总仓库内的评测记录。它检查两组的片段、种子、指令日程与阈值，排除重复的名义起点，分别列出通过、跌倒、恢复成功和原本通过但改动后失败的回合数。视频用两倍速显示仿真，左右两侧共享初态和指令，发生跌倒时冻结该侧并标注。

### 起步限幅与最后停步验证

`LimitedGait` 复制并重置上面训练出的 `RecoveryGait`，保留其重启前馈和航向反馈。首次起步和重复步态采用两种不同的修正方式。制动段、停步指令和每段的时间预算保持原样。[配对结果和剩余风险](results/balance/stops/README.md)列出了旧版跌倒的六个起点和另外 60 个扰动起点。

只需运行下面的命令即可从可信的本地权重生成新版，不需要重新训练。直接调用时可用 `Player(;policy=LimitedGait(deserialize(path)))`，其中 `path` 指向原来的 `RecoveryGait` 权重。每个机器人单独创建一个控制器，在新回合开始时调用 `reset!(player,start)`。

```bash
julia --project=. -e 'using SuperVisualMimic, Serialization; mkpath("runs/stops"); serialize("runs/stops/gait.jls", LimitedGait(deserialize("runs/recovery/gait.jls")))'
julia --project=. scripts/demo_balance.jl runs/stops/gait.jls
julia --project=. scripts/demo_stops.jl runs/stops/gait.jls
julia --project=. scripts/compare_stops.jl
```

`compare_stops.jl` 直接校验并汇总仓库中的记录。`demo_stops.jl` 只重跑旧版六次跌倒，默认从 PHP5 测试集读取片段，也可把片段目录作为第二个参数。重跑全部仿真需准备 PHP5 测试片段。两个种子区间分别对应原 120 组和新增 60 组。最后停步第 100 步按原规则计分，再原地站立 150 步，检查累计位移、横漂和末速。两次评分都通过才算延长测试通过。

```bash
julia -t 3 --project=. scripts/balance_stops.jl runs/recovery/gait.jls runs/stops/previous-known.json 2 21
julia -t 3 --project=. scripts/balance_stops.jl runs/stops/gait.jls runs/stops/known.json 2 21
julia -t 3 --project=. scripts/balance_stops.jl runs/recovery/gait.jls runs/stops/previous-held.json 22 31
julia -t 3 --project=. scripts/balance_stops.jl runs/stops/gait.jls runs/stops/held.json 22 31
julia --project=. scripts/compare_stops.jl runs/stops
julia -t 3 --project=. scripts/balance_eval.jl runs/stops/gait.jls runs/stops/balance.json 11
julia -t 3 --project=. scripts/balance_stress.jl runs/stops/gait.jls runs/stops/stress.json 11
julia -t 3 --project=. scripts/balance_endurance.jl runs/stops/gait.jls runs/stops/endurance.json 11
```

### 比较制动后的重启时机

随机时长走停时，周期 LQR 会先完成当前步态周期再制动。同样的停步指令可能留下不同长度的原地站立时间。可用 `SettledGait(lqr,65)` 包装已加载的 `GaitLQRPolicy`。它在每次制动结束后至少站立 65 个控制步，再根据当时的指令决定是否前进。原地站立时间计入这 65 步，期间的短前进指令不会排队。包装器独立复制并重置策略，不改变首次起步和连续直行。原控制器保持不变。

`balance_timing.jl` 的最后一个可选参数为最短站立步数，默认 0。两次评测复用上方拟合的一份本地权重，原来的行走时长和通过阈值保持不变。每局 `delayed` 记录因等待而改发站立指令的控制步数。

```bash
julia -O0 --project=. scripts/balance_timing.jl runs/balance/gait-lqr.jls runs/balance/before.json 21
julia -O0 --project=. scripts/balance_timing.jl runs/balance/gait-lqr.jls runs/balance/after.json 21 65
julia -O0 --project=. scripts/compare_timing.jl runs/balance/before.json runs/balance/after.json 12 21
```

也可直接读取仓库的[逐局配对实验](results/balance/README.md#制动后的重启时机)，只需要 JSON3。选择种子 2–11 复查原有扰动，12–21 复查追加扰动。省略两个种子参数时统计除种子 1 外的全部回合。

```bash
julia -O0 --project=. scripts/compare_timing.jl results/balance/restart-timing.json results/balance/settled-timing.json 2 11
```

## 训练

```bash
julia --project=. scripts/download.jl php5 parkour16
julia -O0 --project=. scripts/audit_clips.jl
# 参数依次为数据集、轮数、输出目录、偶数批量、想象步数
SVM_SNAPSHOT_INTERVAL=6 julia -O0 --project=. scripts/train.jl php5 12 runs/php5 2 32
SVM_SNAPSHOT_INTERVAL=6 julia -O0 --project=. scripts/train.jl php5 30 runs/php5 2 32 --resume
SVM_LOCAL_POLICY=runs/php5/vision.jls julia --project=. scripts/evaluate.jl low_step__forward_walk0.8s_step0s commander runs/php5-low-step.json
julia -O0 --project=. scripts/train.jl parkour16 3 runs/parkour16 2 32
```

数据源和校验值来自[上游数据清单](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/cf889b3f23abd894812b4dd0877268d08aa7a052/src/supervisualmimic/assets.toml)。训练脚本只采样 `train/` 和变体 0–7。NPZ 原始轨迹用于训练，官网路线用于演示。可用 `load_clip(path,p.sim.meta; variant=9)` 直接加载另一个保留变体，然后交给 `play!`。

1. 按参考动作回报分布抽取起点，一半样本跟踪未来 10 帧目标，间隔 5 个控制步，另一半用视觉和方向。两个编码器共享一个解码器。真实 MuJoCo 轨迹用于更新归一化和回放缓冲。
2. 世界模型读取广义坐标状态、关节目标、48 个碰撞探针的间距与法向，共 192 个地形特征。用 8 个状态内的 7 次转移拟合速度变化，提前结束的片段只用有效前缀。四元数、状态积分和 14 个刚体的运动学复用[仓库内的 Julia 实现](../motion/src/supermimic/gencoord.jl)。
3. 从回放中按有效转移数均匀采样动作前的状态。历史只包含同一片段的过去帧，开头缺帧时重复最早的记录。末次动作后的状态只作为世界模型的学习目标。用采样状态展开可微世界模型。每一步从预测位姿更新探针及延迟图像。梯度经过状态、运动学与探针，在深度图处停止。用带生存概率的折扣收益、末端价值和隐变量模仿损失更新策略。模仿目标取自同一视觉样本的运动编码器，梯度只更新视觉分支。价值函数用 GAE 更新，折扣 0.99，λ 为 0.95。
4. MLP 内部线性层权重使用 Muon，其余参数使用 Adam。整体梯度范数上限为 1，策略另按元素裁到 ±0.1。CPU 的 Newton–Schulz 迭代使用 Float32。

### 保存和续训

每轮完成后原子替换 `checkpoint.jls`，其中包含三个网络及优化器、归一化统计、随机数状态、回放和回报采样器。随后追加 `metrics.jsonl` 并导出纯视觉策略 `vision.jls`。设置 `SVM_SNAPSHOT_INTERVAL=6` 每六轮另存 `snapshots/6/vision.jls` 等策略快照，默认不保留历史快照。首次反向传播会花数分钟编译。

`--resume` 指定的轮数是目标总轮数。上例先跑 12 轮，再补到 30 轮。恢复时检查 Julia 版本、训练参数、训练文件顺序和内容摘要。如最后一行日志因中断没有写完，可从断点补齐。已有训练目录需显式续训。请使用同一 Julia 和包版本，只加载可信的本地 `.jls` 文件。

```julia
using Serialization, SuperVisualMimic
p = Player(; policy=deserialize("runs/php5/vision.jls"))
try
    tables = load_tables()
    @show play!(p, tables, first(tables.courses); mode=:clock)
finally
    close(p)
end
```

默认采用较窄的 CPU 网络和小批量，按片段顺序采集。设置 `SVM_WIDTH=full` 可采用上游策略宽度 2048/1024/512/256、视觉特征 128、世界模型 2048/2048/2048、价值网络 256/128。两种宽度均默认每轮更新世界模型 10 次，`SVM_WM_UPDATES=1` 可恢复早期紧凑配置的更新频率。两种配置均使用固定 MJB 物理参数与相机安装位姿，训练加入本体感知噪声和图像扰动。未实现 4,096 个 GPU 并行环境、完整物理域随机化、硬件控制或全部基线，也未进行论文的 90,000 轮 Parkour16 训练。

### 训练对照与动力学验证

```bash
# 只训练视觉分支，允许奇数批量，跳过隐变量模仿
SVM_RECIPE=no-tracker julia -O0 --project=. scripts/train.jl php5 3 runs/vision 2 32
# 仍按 50/50 混合两条路径，每轮只更新一次世界模型
SVM_WM_UPDATES=1 julia -O0 --project=. scripts/train.jl php5 30 runs/one 2 32
# 可选的小样本实验
SVM_JOINT_RESIDUAL=1 julia -O0 --project=. scripts/train.jl php5 30 runs/residual 2 32
julia --project=. scripts/world_eval.jl runs/world.json runs/one/checkpoint.jls runs/php5/checkpoint.jls runs/residual/checkpoint.jls
```

`SVM_JOINT_RESIDUAL=1` 是本仓库新增的实验，默认关闭。它在当前回放的真实转移上为每个关节拟合带正则的两参数模型，用目标角误差和当前速度估计下一步速度变化。世界模型从全零输出层开始，预测剩余变化及根部运动。系数拟合独立于反向传播，动作梯度仍可经过关节响应项。这个开关同时改变初始化和模型结构。

`world_eval.jl` 在每条 `test/` 轨迹的四分之一、二分之一和四分之三处重置。给定相同的参考关节目标及固定随机扰动，在 MuJoCo 中各采 7 步。模型只读取初态和同一串动作，每步根据自己预测的位置重新计算地形探针，不用真实下一帧校正。输出每步的训练损失、根部位置、关节角与关节速度的均方根误差，并列出速度保持不变的对照。这项检验不运行策略。

### 对留出轨迹评分

```bash
# 参数依次为数据集、权重或训练目录、输出目录、地形变体、文件名前缀、相机延迟种子
julia -t 2 --project=. scripts/score.jl php5 official runs/official 8
SVM_TRACKING=1 julia -t 2 --project=. scripts/score.jl php5 runs/php5 runs/scores 8 low_step__ 1
julia -t 2 --project=. scripts/score.jl php5 runs/residual/vision.jls runs/residual-eval 8 low_step__ 1
```

脚本只选择 `test/` 和变体 8、9。独立权重用轮次 0 标记，训练目录会按数值顺序读取全部策略快照。每个快照各跑一次 `clock` 和 `commander`，输出 `itN_clock.json`、`itN_commander.json`。按[上游 score.py](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/cf889b3f23abd894812b4dd0877268d08aa7a052/src/supervisualmimic/scripts/score.py)的汇总规则，`summary.json` 先取两种模式的平均条数，再取最后四个快照的均值。少于四个时使用全部可用快照。单一官网权重只能代表一个快照。

- `crossed_all_on_feet` 只统计有障碍、越过全部障碍且末步仍符合参考高度和倾斜要求的路线。途中失衡后恢复也可计入。无障碍路线只参与其他诊断。
- `strayed` 表示曾经偏离，`lost` 表示最后一步仍偏离。默认阈值为骨盆高度差超过 0.25 米或投影重力竖直分量相差超过 0.8。另记首次偏离的步号、参考帧和原因。`failed` 表示未到最后参考帧、末步偏离或距终点至少 0.5 米。
- `SVM_TRACKING=1` 另算 14 个身体的全局及重对齐后的位置误差和 29 个关节的平均绝对角误差。Julia 接口 `diagnose!(p,tables,clip; tracking=true)` 和 `compare_policies!(a,b,tables,clip)` 支持单条 NPZ 轨迹及同种子成对比较，差值为后者减前者。
- 这里沿用本地 MuJoCo 的干净相机与动作后计分，按时间控制时从第 2 个参考帧开始计分。上游训练环境在动作前计分，包含重置帧。均值、步数及超时末帧可能有差异。评分使用原始 NPZ 精度，无第 269 号路线的专用提示。网页复现仍使用 `scripts/evaluate.jl`。

可在第一处障碍前截断测试，比较保留箱体、移除箱体、移除箱体并保持站立三种条件。第二条命令根据仓库内的实测记录生成离线中文报告，可筛选低台阶、偏离或失败的片段和不同轮次的结果。

```bash
julia --project=. scripts/approach.jl runs/php5/vision.jls runs/approach.json
julia --project=. scripts/score_report.jl runs/scores.html 官网权重=results/php5/official 双编码器=results/php5/ours 关节响应实验=results/php5/residual 旧版短训=results/php5/previous
```

## 测试和证据

```bash
julia -O0 --project=. test/runtests.jl
# 下载 php5 后启用真实采集、32 步反向传播、站立训练和周期反馈的闭环测试
SVM_TRAIN_TEST=1 julia -O0 --project=. test/runtests.jl
```

无外部资源时运行几何、噪声、策略、梯度、采样、优化器和合成 NPZ 测试。找到模型后，额外检验真实 G1 骨架、可微探针、五组官方样例、指令与闭环。详见[结果与统计定义](results/README.md)。保留上游 [Apache 2.0](LICENSE)、[NOTICE](NOTICE) 和 [Unitree 许可](LICENSE-Unitree)。
