# 从零训练与双足行走

如需在没有官方权重、外部示范和仿真前瞻的条件下训练双足行走，请先看[分阶段训练和测试结果](SCRATCH.md)。

本页记录此前的两个实验。第一，随机初始化的紧凑 TD-MPC2 能否只靠仿真交互学会控制。第二，怎样让已有的 5M 双足策略减少跌倒。**本页前瞻对照组使用官方权重和额外仿真。**

## 只靠仿真交互学习

在 `tdmpc2/` 中运行，环境为 Linux x86_64、Julia 1.12.6、单线程 BLAS。只训练时可以跳过所有官方权重。

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/setup.jl --sim-only
julia -O1 --project=. scripts/train.jl cartpole-balance 12 runs/td-balance prior
julia -O1 --project=. scripts/train.jl walker-walk 20 runs/td-walk prior
julia -O1 --project=. scripts/train.jl cartpole-balance 12 runs/td-balance-mppi mppi
```

命令依次指定任务、总回合数、输出目录和采集方式。每个实验用空目录开始。首次编译和在线规划在 CPU 上都可能需要数分钟。续训使用相同配置，追加 `resume`，总回合数包含已完成的回合。

```sh
julia -O1 --project=. scripts/train.jl walker-walk 30 runs/td-walk prior resume
julia -O1 --project=. scripts/assess.jl results/training/td-balance/best.tdm runs/check prior 1,2,3,4,5
```

**文件用途**

- `training.jls` 保存训练器、两组 Adam 动量、目标网络、回放、步数和随机数状态。只加载自己生成的本地 Julia 快照。相同平台、依赖及运行选项下，测试验证了恢复后下一次更新和下一回合的可重复性。
- `best.tdm` 和 `latest.tdm` 是可直接部署的世界模型、策略和双 Q 网络，包含数值头部、小端 Float32 权重和 SHA-256 校验。加载时不执行 Julia 反序列化。推荐用 `load_policy(path)` 加载，用 `rollout(model, ControlTask(String(model.name)))` 评测。
- `config.json` 和 `history.jsonl` 记录超参数、每轮采集回报、开发集均值、累计决策数、更新数和最后一个批次的各项损失。`initial/` 与 `selected/` 保存相同测试种子的完整轨迹。

### 学习算法

[学习器](src/learning.jl) 手写了 LayerNorm、Mish、每组 8 维的 SimNorm 和多步动力学反向传播。使用 64 维隐藏层、32 维潜变量、两个 Q 头和 101 个 symlog 分箱。不同于官方 5M 网络，这个 CPU 版本缩小了宽度和集成规模，省略了 dropout。动作策略、奖励、动力学、编码器和 Q 头均从本地初始化，无外部权重输入。

- [回放](src/training.jl) 按完整回合淘汰，均匀抽取有效起点，每批 32 个长度为 3 的连续片段。时间截断保留 bootstrap，真正终止时屏蔽末端价值。采集前两回合使用均匀随机动作，之后使用带噪策略或小预算潜空间 MPPI，额外探索噪声标准差为 0.25。
- 每回合 500 个决策，结束后更新 250 次。世界模型损失为潜状态一致性误差的 20 倍，加上奖励交叉熵和双 Q 交叉熵各 0.1 倍。时间权重按 0.5 递减。下一观测编码和 TD 目标停止梯度，目标采用两个慢更新 Q 的较小值，折扣 0.99，目标网络插值系数 0.01。
- 策略更新时通过冻结的双 Q 对动作求导，使用重参数化、价值尺度归一化和熵项。世界模型、策略分别更新，梯度范数裁剪至 20，Adam 学习率 0.0008，编码器为其 0.3 倍。纯在线训练的示范损失系数为 0。
- 训练种子从 1001 开始。每轮用 401、402、403 直接执行无噪策略，按平均回报保留最佳权重，包含未训练的第 0 轮。测试种子 1–5 不进入回放和选模。每个配置只跑了一个训练随机种子。下表中的 `mppi` 指采集时每轮 16 个候选、4 个精英、2 条策略轨迹、两轮迭代。所有测试列均用策略均值以便比较。

| 任务与采集方式 | 决策数 | 更新数 | 选中回合 | 初始测试回报 | 选中策略测试回报 |
|---|---:|---:|---:|---:|---:|
| [倒立摆平衡 · prior](results/training/td-balance/history.jsonl) | 6000 | 3000 | 11 | 326.8 | **891.2** |
| [倒立摆平衡 · mppi](results/training/td-balance-mppi/history.jsonl) | 6000 | 3000 | 0 | 326.8 | 326.8 |
| [双足行走 · prior](results/training/td-walk/history.jsonl) | 10000 | 5000 | 12 | 27.9 | **54.4** |

[训练结果与单回合指标](results/training/summary.json) 中保留了初始模型与选中模型的分数。倒立摆的直接策略训练在第 11 轮达到开发集 895.6 分，第 12 轮回落至 379.0 分。选中的策略在 5 个测试初态的 2500 个决策点上，杆的竖直余弦全部达到 0.995，但小车末帧仍偏离中心约 1 米。仅凭短训练还不能推断长期收敛性。

MPPI 采集组在开发集上的最佳直接策略是未训练的初始模型，故表中选中第 0 轮。这组最后一轮的开发集均分只有 230.5。部署时也启用 16 × 2 潜空间 MPPI，最后一轮在 401–403 上达到 560.2，初始模型在这些种子上为 340.2。此项仅是开发集诊断。复查可用 `scripts/assess.jl results/training/td-balance-mppi/latest.tdm runs/mpc-check mppi 401,402,403`。

[双足在线学习的选中模型](results/training/td-walk/best.tdm) 在 5 个测试初态均未走稳。把同一紧凑模型交给下文的仿真前瞻控制，均分从 54.4 提到 93.5，仍不足以解决步态问题。可用 `scripts/assess.jl results/training/td-walk/best.tdm runs/td-walk/preview preview 1,2,3,4,5` 复跑。

## 双足行走对照

![左侧原策略与右侧前瞻控制在同一初态下的实际画面](results/walking/preview.png)

```sh
julia --project=. scripts/setup.jl --task=walker-walk
julia -O1 --project=. scripts/walk.jl
python validation/walking.py --replay --group prior=runs/walking/prior --group preview=runs/walking/preview --json runs/walking/metrics.json --csv runs/walking/episodes.csv
python validation/walk_report.py --group 直接策略=runs/walking/prior --group 前瞻纠偏=runs/walking/preview --output runs/walking/compare.html
MUJOCO_GL=egl LP_NUM_THREADS=1 python validation/walk_movie.py --seed 1
```

前两条命令生成回合。离线 HTML 只需要 Python 标准库。独立物理复核及视频依赖见 [validation/requirements.txt](validation/requirements.txt)，视频还需要 FFmpeg 和 EGL。复核直接使用记录的 Float64 执行器控制量。脚本先检查 6 个控制量的原生范围均为 [−1, 1]。重复做等价的缩放会引入浮点舍入，在接触切换后可能改变轨迹。

### 控制器

[WalkPlanner](src/walking.jl) 在单独的 MuJoCo 实例中根据 24 维观测重建躯干高度、各关节相对角度和速度。平地运动具有平移不变性，副本把不可观测的水平原点设为 0。原版环境的初态、执行频率、积分、奖励及终止条件均保持不变。

首次决策最多尝试 32 个首动作，各看 48 步，前 20 步留给起身。后续最多 12 个候选，各看 28 步。每条分支先尝试当前策略动作或带扰动的动作，后面继续用同一策略。候选评分综合原任务奖励、躯干高度、直立程度、角速度以及与 1.45 米/秒的速度差。安全余量小的时候缩短重规划间隔。额外惩罚只影响动作选择，不计入评测回报。计划器随机种子固定为 21，与初态无关。

在下述 20 个初态上，每回合额外模拟约 2600 次决策。原论文的 MPPI 使用神经网络预测潜状态。两种方法所需的信息和计算量不同。这里只验证平地仿真，尚未验证地形变化、传感误差或真机。

### 结果与判据

原 5 个种子 1–5 加上 15 个新种子 501–515，两个控制器在同一初态各运行 500 次决策，每次跨 0.05 秒。开发集 101–116 单独保留，包含一个中途跌倒后恢复的回合（112）。它没有包含在下表的配对评测中。

| 同一批 20 个初态 | 直接策略 | 前瞻纠偏 |
|---|---:|---:|
| 平均回报，满分 1000 | 381.0 | 962.4 |
| 起身窗口后倒地总次数 | 80 | 0 |
| 无倒地回合 | 3 | 20 |
| 稳定姿态帧占比 | 41.01% | 99.98% |
| 最后 5 秒稳定的回合 | 4 | 20 |
| 平均净速度，米/秒 | 1.28 | 1.45 |
| 每回合平均双脚领先交换次数 | 9.2 | 29.0 |
| 综合行走达标 | 0 | 19 |

[逐回合 CSV](results/walking/episodes.csv) · [指标和重放误差](results/walking/metrics.json)

- 给起身留出 60 次决策。第 61–500 步，躯干高至少 1.0 米且直立余弦至少 0.75 计稳定。连续 5 步高度低于 0.8 米或余弦低于 0.5 计一次倒地，连续 5 步稳定后允许再次计数。
- 综合达标要求零倒地，评测段和末 100 步的稳定率均至少 95%，末帧稳定，两段净速度均至少 0.5 米/秒，且两段中每秒双脚交换领先至少一次。足中心前后差需达到 10 厘米。种子 513 末段交换了 4 次，低于要求的 5 次，尽管全程没有倒地。
- 前瞻控制有 92.6% 的半秒窗口净速度落在 0.5 至 2.0 米/秒之间。两脚胶囊同时高出地面 1 厘米的采样帧占 16.3%。该比例基于几何位置及 50 毫秒采样，不能等同于连续接触测量。步态包含短暂腾空。
- 可选的 `launch` 模式另需 `--task=walker-run`，只在起步时做前瞻，之后迁移高速跑动策略。它不参与以上行走对照。

## 用示范训练紧凑模型

```sh
julia -O1 --project=. scripts/walk.jl runs/dev preview "$(seq -s, 101 116)"
julia -O1 --project=. scripts/imitate.jl runs/dev/preview runs/distill 8
python validation/training.py runs/td-walk runs/td-balance runs/td-balance-mppi runs/distill --output runs/training.json
```

示范来自独立开发集的 16 个完整回合，生成时依赖官方模型。学生网络随机初始化，训练时不加载教师权重。保留每条轨迹并多采一次前 50 步，示范动作均值的均方误差权重为 12。导出时将观测标准化折叠进编码器第一层。该分支用于比较示范辅助学习，与无示范在线训练分列。

[示范训练记录](results/training/distill/history.jsonl) 显示，固定训练批次的动作均方误差从 0.681 降至 0.089。开发集选中第 1500 次更新的模型，用策略均值控制时，20 个评测初态平均回报 66.3，综合行走达标 0/20。只拟合演示动作仍有明显的闭环误差。[重放与步态指标](results/training/walking.json) 包含该学生模型和两种无示范双足部署方式。

## 回归检查

```sh
julia --project=. scripts/setup.jl --single
TDMPC_REQUIRE_FULL=1 julia --project=. -O1 -e 'using Pkg; Pkg.test(;julia_args=["-O1"])'
python -m unittest validation.test_walking
python validation/audit.py
```

测试覆盖数值差分、目标网络更新、连续片段采样、终止掩码、训练状态恢复、权重往返、前瞻副本与真实仿真隔离。原 193 回合的基准数据仍由 `validation/audit.py` 单独校验。
