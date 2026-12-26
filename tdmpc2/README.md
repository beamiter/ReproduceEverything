# TDMPC2.jl

用 Julia 复现 [TD-MPC2](https://arxiv.org/abs/2310.16828) 的状态输入推理和潜空间规划。给定当前观测，控制器可以直接输出策略均值，也可以用学习到的动力学模型预测未来三步，结合奖励和末端价值选择当前动作。

支持 6 个 DMControl 域里的 12 个任务。可用的官方模型包括 MT30-1M、MT80-1M 和每个任务的 5M 单任务模型，共 14 份。这里的 30 和 80 是预训练任务总数。本次复现覆盖两个多任务模型共有的前 12 个任务。新加入的单任务训练器支持随机初始化、在线采样和断点续训。暂未覆盖视觉编码器、多任务联合训练和其余任务。

![种子 3 下，四个单任务模型分别控制双足跑动、猎豹跑动、机械臂到达和双连杆摆起](results/preview.png)

## 从零训练与双足行走

[双足从零训练与实测结果](SCRATCH.md) · [逐步推理与基准](SCRATCH.md#逐步推理) · [训练日志](results/scratch/history.jsonl) · [20 个配对初态](results/scratch/primary.csv) · [100 个新初态](results/scratch/fresh.csv)

仅安装仿真资源即可从随机初态完成双足起身和行走。CMA-ES 学习起身动作，PPO 学习周期性 PD 参考上的力矩修正。还可以用自训策略采集的转移训练紧凑 TD-MPC2。两种控制器都不需要官方权重、外部示范或仿真前瞻。各自在 20 个原测试初态和 100 个新增初态上全部走稳。原 20 个初态的平均回报分别为 900.17 和 896.90。

在 `tdmpc2/` 中运行以下命令可以分别测试两种策略。TD-MPC2 迁移版执行时只需 [gait.tdm](results/scratch/td/gait.tdm) 和 [rise.json](results/scratch/td/rise.json)。

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/setup.jl --sim-only
julia -O1 --project=. scripts/scratch_walk.jl eval
julia -O1 --project=. scripts/scratch_td.jl eval results/scratch/td runs/scratch-td
```

![同一初态下的随机初始化与从零训练对照](results/scratch/preview.png)

原有[紧凑 TD-MPC2 训练、官方权重与前瞻对照](TRAINING.md)保留在独立路径中。不同方法的训练数据、先验和每步计算预算不同，不能把分阶段控制器的结果归给原版 TD-MPC2。

## 从一个回合开始

使用 Julia 1.12，实测 1.12.6。仿真需要 Linux x86_64 和 C 编译器。首次安装会访问 Julia 包仓库、Hugging Face 和 PyPI。Julia 从官方 wheel 提取 MuJoCo 3.3.7 动态库、头文件和 dm_control 1.0.34 场景，在本地编译字段访问桥。运行控制器不需要 Python 或 GPU。

```sh
cd tdmpc2
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/setup.jl --task=walker-walk
julia --project=. scripts/evaluate.jl prior mt30,mt80,single walker-walk 1
julia --project=. scripts/report.jl
```

打开 `runs/report.html`，两侧可以选择不同控制器，进度条和回报曲线共用时间轴。原始观测、动作、奖励及几何位置在 `runs/prior_500/`。报告读取 `runs/` 下已有的 500 步回合。重复运行同一设置会覆盖对应文件。

* `scripts/setup.jl` 默认安装两个多任务模型和仿真资源。`--task=任务名` 可重复使用，`--single` 安装全部单任务权重，`--models-only` 跳过仿真资源。
* `scripts/evaluate.jl` 依次接受控制方式、模型列表、任务列表、种子数、决策步数。支持 `prior`、`small`、`full`。模型和任务用英文逗号分隔，种子从 1 开始。默认使用两个多任务模型、12 个任务、1 个种子和 500 步。
* 单独分发的 Linux 离线包内含模型、动态库、场景及依赖包源码，需要自备 Julia 1.12。解压后在包目录运行 `sh offline.sh` 即可复跑单任务行走。可用 `sh offline.sh scripts/evaluate.jl small mt30 walker-walk 1 10` 试跑 10 步规划。离线包内的报告可直接打开。

## 比较控制器

每次决策执行两步环境控制并累加奖励。每回合 500 次决策，最高 1000 分。下表为直接使用策略均值时，种子 1 至 5 的平均回报。三列使用相同的环境初态。单任务模型和多任务模型同时存在参数量、训练数据和任务范围差异，无法从这张表单独确定哪一项导致了差距。

| 任务 | MT30 1M | MT80 1M | 单任务 5M |
|---|---:|---:|---:|
| walker-stand | 252.8 | 76.3 | 856.3 |
| walker-walk | 57.2 | 22.5 | 391.3 |
| walker-run | 45.0 | 14.5 | 750.3 |
| cheetah-run | 15.7 | 11.3 | 487.6 |
| reacher-easy | 198.6 | 6.0 | 990.2 |
| reacher-hard | 194.6 | 1.4 | 985.4 |
| acrobot-swingup | 8.1 | 32.3 | 676.6 |
| pendulum-swingup | 0.0 | 545.2 | 859.8 |
| cartpole-balance | 149.1 | 237.7 | 999.8 |
| cartpole-balance-sparse | 55.4 | 12.2 | 1000.0 |
| cartpole-swingup | 211.2 | 227.4 | 158.6 |
| cartpole-swingup-sparse | 0.0 | 0.0 | 0.0 |

### 规划预算

以下对照只使用种子 1。小预算 MPPI 每轮采样 32 条轨迹，其中 4 条来自策略，保留 6 条，迭代 2 轮。表中每格为直接策略 → 小预算规划。12 对中有 9 对得分提高、1 对持平、2 对下降。MT80 在双连杆摆起和困难到达两项上退步。

| 任务 | MT30 1M | MT80 1M |
|---|---:|---:|
| walker-walk | 63.7 → 173.2 | 16.4 → 229.9 |
| cheetah-run | 14.1 → 29.0 | 3.7 → 13.7 |
| reacher-hard | 0.0 → 580.0 | 3.0 → 0.0 |
| acrobot-swingup | 14.9 → 24.7 | 153.5 → 30.9 |
| pendulum-swingup | 0.0 → 0.0 | 901.0 → 934.0 |
| cartpole-swingup | 211.0 → 289.9 | 269.0 → 501.8 |

完整预算使用每轮 512 条轨迹、24 条策略轨迹、64 条精英轨迹和 6 轮迭代。种子 1 下 MT30 的双足行走回报从直接策略的 63.7 分升至小预算的 173.2 分，完整预算得到 **259.2 分**。末帧躯干高度只有 0.32 米，行走后段仍然失稳。本机 CPU 单线程 BLAS 运行这一个完整规划回合耗时约 726 秒。小预算和完整预算都只评估了一个初态，以上回报不能直接与论文的跨种子成绩比较。

[逐回合回报](results/returns.csv) · [直接策略重放](results/replay_prior_500.json) · [小预算重放](results/replay_small_500.json) · [完整预算重放](results/replay_full_500.json) · [模型误差](results/comparison.json)

## 运行原理

1. [加载器](src/model.jl) 按 [固定 SHA-256](checkpoints.sha256) 核实文件，从官方 PyTorch ZIP 中读取 Float32 数值存储。不会执行 pickle，布局只适用于列出的版本。多任务模型按上游顺序填充观测和控制量并拼接任务嵌入。单任务模型按任务名称检查匹配。
2. 编码器和动力学使用 LayerNorm、Mish 和每组八维的 SimNorm。奖励头和 Q 头输出 101 个分箱，在 symlog 域求期望后做 symexp。多任务模型有 2 个 Q 头，单任务模型有 5 个。
3. [MPPI](src/planning.jl) 使用上一步均值平移后的序列作初值，混合随机策略轨迹和截断高斯候选。以折扣 0.99 累加奖励，末端使用两个不同 Q 头的均值。温度系数 0.5，标准差限制在 0.05 到 2 之间。按 Gumbel 采样选择精英轨迹并执行首个动作。评估时规划本身仍然有随机性。
4. [仿真](src/simulation.jl) 用 Julia 实现 NumPy RandomState 兼容的初态、控制重复、环境观测、奖励与终止步数。物理积分调用 MuJoCo 原生库。[回放](scripts/report.jl) 显示几何体在运动平面上的投影，保留约四位小数。误差评测使用原始记录。

```julia
using TDMPC2, LinearAlgebra
BLAS.set_num_threads(1)
model = load_model(:mt30)
task = ControlTask("walker-walk")
world = World(task; seed=1)
planner = Planner(task; seed=1)
try
    obs = observe(world)
    action = plan!(planner, model, obs; t0=true)
    next_obs, reward = step!(world, action)
    @show action reward
finally
    close(world)
end
```

## 验证与复跑

```sh
julia --project=. scripts/setup.jl --single
TDMPC_REQUIRE_FULL=1 julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. scripts/evaluate.jl --benchmark
julia --project=. scripts/report.jl
```

完整测试要求 14 份模型和仿真资源。未设置 `TDMPC_REQUIRE_FULL` 时会跳过缺失的资源，仍可测试数学函数及可用的模型。基准命令运行 180 个直接策略回合、12 个小预算回合和 1 个完整预算回合。已发布的记录使用单线程 BLAS，直接策略和小预算使用 Julia `-O1`，完整预算使用 `-O3`。不同 CPU、BLAS 和编译选项可能改变接近并列的排序，进而改变闭环轨迹。

### 独立对照

[官方代码](https://github.com/nicklashansen/tdmpc2/tree/332f19e4aba4bffe2dc736f45ea7f7bdc585903a) 的默认构造函数会创建 CUDA 优化器。可选的 [Python 校验](validation/reference.py) 在 CPU 构造相同的 WorldModel，调用上游推理、估值和规划方法。早期的 3 份倒立摆文件使用扁平层名，校验脚本只改键名，保留张量及顺序。

* 36 组初始状态下，编码器、策略均值、下一潜状态、奖励、Q 头最大绝对误差依次为 1.02e-6、9.92e-5、4.95e-6、1.08e-6、1.99e-4。
* 6 组完整预算单步规划共享预热均值、高斯噪声和 Gumbel 样本。最终均值最大绝对误差 0.000539，动作最大绝对误差 0.01275。MT80 的倒立摆摆起在第 5 轮有一条候选进出前 64 名。结果文件中的 `ranks` 是排名不一致的位置数，`changes` 是精英集合新增的候选数，`value` 是该轮候选估值最大绝对误差。
* 逐步将 Julia 控制量送入官方 dm_control，复核观测和回报。193 个回合、96,500 个决策点的观测最大绝对误差为 0，每次决策的奖励最大绝对误差小于 6e-16，整回合回报误差小于 4e-13。对 9 万个直接策略决策，再把同一观测送到 PyTorch 批量计算动作，最大绝对误差 0.001586。重放验证给定控制量的环境行为，未要求两个独立采样的控制器产生相同的长期轨迹。

复核需要 Python 3.12。以下命令在完成 `--benchmark` 后运行。CPU 版 PyTorch 2.8.0 已验证。可选视频还需要 FFmpeg、DejaVu 字体和可用的 EGL 环境。

```sh
git clone https://github.com/nicklashansen/tdmpc2.git runs/upstream
git -C runs/upstream checkout 332f19e4aba4bffe2dc736f45ea7f7bdc585903a
python -m pip install -r validation/requirements.txt
python validation/reference.py runs/upstream --single
julia --project=. validation/compare.jl
python validation/replay.py runs/upstream
python validation/audit.py runs
MUJOCO_GL=egl python validation/movie.py
```

校验生成 `runs/reference.zip`、`runs/reference.json`、`runs/comparison.json` 和 `runs/replay_*.json`。测试用的 [固定参考值](test/reference.json) 保存同一批观测和模型输出。视频以种子 3 的 Julia 动作驱动原版渲染器，每两次决策取一帧，按决策步对齐。不同任务的实际仿真时长不同。

可用标准库命令 `python validation/audit.py` 离线检查已提交的 193 行回报、重放记录和模型误差。单独分发的原始轨迹压缩包解压到本目录可恢复 `runs/` 中的原始 JSON 记录和固定规划采样。

权重来源、版本和授权见 [NOTICE](NOTICE)。
