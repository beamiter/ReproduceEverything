# UnitreeRLGym.jl

用 Julia 复现 [Unitree RL Gym 的 MuJoCo 部署流程](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b/deploy/deploy_mujoco)。包含官方三套预训练权重、带记忆的策略推理、关节 PD 控制、分段指令回放和无窗口仿真。这个目录可以独立使用。

| 机器人 | 参数名 | 观测维数 | 电机数 | 髋部关节顺序 |
| --- | --- | ---: | ---: | --- |
| G1 | `g1` | 47 | 12 | 俯仰、侧倾、偏航 |
| H1 | `h1` | 41 | 10 | 偏航、侧倾、俯仰 |
| H1-2 | `h1_2` | 47 | 12 | 偏航、俯仰、侧倾 |

三款模型都使用 64 个隐藏单元的单层 LSTM、32 维全连接层、ELU 和线性动作头。G1 和 H1-2 的输入输出维度相同，关节顺序、增益和权重各自独立。加载器按 SHA-256 识别原始 `.pt`，直接读取张量，不执行归档内的代码或 pickle。使用独立的 `Memory` 实例即可让多个环境共享同一模型。

## 先跑离线推理

在本目录使用 Julia 1.12。首次安装依赖后，推理和参考回放都可离线运行，无需 Python、PyTorch、GPU 或 MuJoCo。

```bash
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/infer.jl g1
julia --project=. scripts/verify.jl
julia --project=. -e 'using Pkg; Pkg.test()'
```

`infer.jl` 默认给出一个合成直立姿态的观测、原始动作与目标角。可将第二个参数设为 JSON 文件，内容为按时间排列的观测向量数组，例如 [两帧 G1 输入](examples/g1.json)。每次调用从零记忆开始，同一文件内连续传递记忆。

```julia
using UnitreeRLGym
const U = UnitreeRLGym
policy = U.load_policy(:h1)
memory = U.Memory(policy)
action = zeros(Float32, 10)
U.act!(action, memory, policy, zeros(Float32, 41))
U.reset!(memory)
```

[参考验证](results/verification.json) 在每款机器人上连续回放 160 帧，共 5,440 个关节输出。以官方记录的相同观测为输入，最大动作绝对误差为 9.54×10⁻⁷。将 Julia 自己的动作反馈到下一帧，最大误差为 1.61×10⁻⁶。给定相同原始状态和上一动作，观测、目标角与 PD 力矩逐值一致。详见[参考数据生成方式](test/data/README.md)。

## 运行官方场景

完整包附三个原始 MJCF 场景、引用的网格和 Linux x86-64 双精度 MuJoCo 3.3.7 动态库。只有源码时，用以下命令将官方场景导入一个新目录，并把 `MUJOCO_LIBRARY` 设为本机动态库路径。若已有对应提交的 Git 克隆，可在 `assets.jl` 命令末尾追加克隆路径进行离线导入。

```bash
export UNITREE_ROOT="$PWD/assets"
export MUJOCO_LIBRARY="$PWD/lib/libmujoco.so.3.3.7"
# 完整包已包含 assets，跳过下一行
julia --project=. scripts/assets.jl "$UNITREE_ROOT"
```

也可以直接把 `UNITREE_ROOT` 设为官方仓库根目录。下面的命令依次运行默认 60 秒直行、分段指令、三款机器人对照、绘图和完整测试。

```bash
julia --project=. scripts/play.jl "$UNITREE_ROOT" g1
julia --project=. scripts/play.jl "$UNITREE_ROOT" h1_2 examples/commands.json
julia --project=. scripts/evaluate.jl "$UNITREE_ROOT" paths.json > evaluation.json
julia --project=. scripts/paths.jl paths.json paths.svg
julia --project=. test/runtests.jl
```

[指令样例](examples/commands.json) 中 `ticks` 是 50 Hz 的控制周期数，`command` 是机体前进速度、侧向速度与偏航角速度，单位为 m/s、m/s、rad/s。片段间不清空记忆。每个周期先用上一次的目标角执行 10 次 2 毫秒的物理步，然后根据实测状态和本次指令推理。初始关节位置取自 XML，初始目标取自 YAML。第一帧推理发生在 20 毫秒，动作在下一控制周期生效。

## 直行实验

命令为前进 0.5 m/s，持续 60 秒。每种设置从同一场景初态和零记忆开始，独立运行 30,000 次物理步。下表是相对于初始航向直线的**最大绝对横向偏移**，按 50 Hz 统计。

| 模型 | 官方流程 | 仅航向反馈 | 航向与位置反馈 | 加入位置反馈后前进距离 |
| --- | ---: | ---: | ---: | ---: |
| G1 | 11.182 m | 0.456 m | 0.030 m | 28.33 m |
| H1 | 3.660 m | 1.832 m | 0.102 m | 25.60 m |
| H1-2 | 20.837 m | 3.572 m | 0.171 m | 30.15 m |

![三款机器人在相同前进指令下的原始轨迹和循线轨迹](results/paths.svg)

图中轨迹按 1 Hz 抽样，右下表给出带符号的终点横移。[完整指标](results/evaluation.json) 另含最低骨盆高度、最大倾斜、累计转角和水平速度误差。速度误差按航向旋转到水平机体坐标系，对每帧二维速度误差的平方范数求平均并开方。H1 的前进距离仍低于指令对应的 30 米。

默认 `U.rollout(sim, controller)` 保持官方指令。可选的 `heading_gain=1.0` 根据航向误差校正偏航角速度，修正量限于 ±0.5 rad/s。再设 `lookahead=1.0` 时，用仿真器的世界位置，朝初始直线上前方 1 米的目标点转向。这项扩展仅用于恒定正向直行，未修改权重。三个场景均为平地，尚未验证定位噪声、地形扰动或真机效果。

```julia
using UnitreeRLGym
sim = UnitreeRLGym.Simulator(ENV["UNITREE_ROOT"], :g1)
try
    controller = UnitreeRLGym.Controller(:g1)
    result = UnitreeRLGym.rollout(sim, controller; ticks=3000, heading_gain=1.0, lookahead=1.0)
    @show result.displacement result.max_lateral
finally
    close(sim)
end
```

独立闭环会积累浮点和接触差异。关闭扩展，用相同指令与上游各跑 60 秒，终点三维位置差为 G1 约 0.010 毫米、H1 约 0.005 毫米、H1-2 约 0.420 米。H1-2 在前 2 秒的终点差约 3.5×10⁻⁸ 米。短程同帧验证与长程运动轨迹分别报告。

## 8 字转弯实验

[两段指令](examples/turns.json)让机器人以 0.5 m/s 前进，先向左以 π/10 rad/s 转 20 秒，再以同样速率向右转 20 秒。理想路线是两个半径约 1.59 米的圆，共 20 米。机器人需要在指定时刻回到交点，所以按时间对齐位置，即使走过了同一条曲线，迟到也会计入误差。

沿用上面的场景和动态库，比较三种设置。也可以替换为自己的分段指令文件。

```bash
julia --startup-file=no --project=. scripts/play.jl "$UNITREE_ROOT" compare examples/turns.json > turns.json
```

下表前三列数值为水平位置均方根误差，最后两列为同时启用航向和位置反馈的最大误差和终点误差。单位均为米。每款机器人、每种设置各运行一次，均从相同模型的 XML 初态和零记忆开始。

| 机器人 | 原始指令 | 仅航向 | 航向和位置 | 最大误差 | 终点误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 | 2.378 | 0.153 | 0.051 | 0.120 | 0.043 |
| H1 | 2.184 | 0.490 | 0.089 | 0.214 | 0.073 |
| H1-2 | 2.605 | 0.446 | 0.104 | 0.230 | 0.134 |

[九次闭环记录](results/turns.json)包含 50 Hz 统计和 2 Hz 轨迹样本。按 `sample_seconds` 将 `reference_path` 与每个机器人 `raw`、`heading`、`tracked` 中的 `path` 对齐即可绘图。加入位置反馈后，三款机器人的航向均方根误差均略有增加，G1 从 0.039 升至 0.042 rad。实验使用 Julia 1.12.6、单线程 BLAS、MuJoCo 3.3.7 和无噪声仿真定位，未验证实机和复杂地形。

- `U.reference_step((x,y,yaw),command,dt)` 对机体前向、横向和偏航速度作分段常值积分，直行和圆弧都使用解析解。参考轨迹始终由原始指令决定。
- 在 `U.rollout` 中设 `heading_gain=1.0, position_gain=1.0`，每帧把世界坐标系的位置误差旋转到实测航向下，对应的二维速度修正量模长限制在 0.25 m/s 内。航向误差取最短转角，偏航速度修正限制在 ±0.5 rad/s。两项增益的单位均为每秒，默认为零。位置增益和直线前视距离 `lookahead` 不能同时启用。
- 第一次执行 10 个物理步时尚未发出策略动作。第 t 帧的实测位姿对照前 t−1 个指令积分后的位姿。`compare` 在 2,000 帧指令后多运行一个控制周期，使末条指令生效，总仿真时间为 40.02 秒，参考时间为 0 至 40 秒。直接用 `play.jl` 指定机器人时，仍按输入的总周期数运行。
- `position_rmse`、`heading_rmse_rad` 覆盖所有测量帧。`applied_velocity_rmse` 从第 2 帧起把实测机体水平速度与前一帧的原始速度指令比较，仅一帧时无值。为便于复核历史直行记录，`velocity_rmse` 仍比较每帧刚发出的指令。

本次覆盖官方发布策略的推理与 MuJoCo 部署。未移植 Isaac Gym 训练器、可视化窗口或实机通信。版本与授权见 [NOTICE](NOTICE) 和 [LICENSE](LICENSE)，测试记录见 [tests.txt](results/tests.txt)。
