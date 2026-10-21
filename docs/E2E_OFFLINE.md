# 合成几何闭环评测合同

本模块是 `e2e/offline_driving.jl` 中的小型、状态可观测二维模拟器。它用精确模拟位置、航向、速度、目的地、路线编码及静态障碍几何评测策略，每次只执行动作块的首个动作，再重新观测。没有摄像头、图像、传感器噪声或真实交通数据。学习模型的接入和训练由 `e2e/offline_policy.jl` 完成，复用已有动作头；几何参考控制器的结果与学习模型结果必须分别报告。

本轮行为对标的来源、范围和未实现项见 [E2E_STAGE2.md](E2E_STAGE2.md)。这里的“停车”指前进到给定目标点后低速停稳，不包含寻找空车位、倒车、泊车空间规划或真实车辆操作。

## 运行

从仓库根目录运行，使用已经配置好依赖的 Julia E2E 环境：

```sh
julia --startup-file=no --project=e2e e2e/offline_driving_test.jl
```

不需要加载 Plots。直接运行参考策略及成对比较：

```julia
include("e2e/e2e_final.jl")
using .JuliaFunE2E

cases = synthetic_offline_scenarios(split=:test, seed=20261021)
reference = [run_closed_loop(reference_offline_policy, case; seed=42+i)
             for (i, case) in enumerate(cases)]
println(summarize_closed_loop(reference))

# 替换为学习策略；接口是 policy(observation) -> [steer, acceleration]。
# 也可返回 actions=[2,H] / [2,H,1] 的 NamedTuple，仍只执行首动作。
stationary = observation -> Float32[0, 0]
paired = evaluate_paired(reference_offline_policy, stationary, cases; seed=42)
for pair in paired.pairs
    println((pair.id, pair.baseline.terminal, pair.candidate.terminal,
             pair.baseline.progress, pair.candidate.progress))
end
```

`[0,0]` 表示零转角、零加速度；有初速的车辆会滑行，不等于制动。测试中的“无限静止”反例明确从零速度起步，并以超时失败结束。

## 固定场景、分离与成对比较

`synthetic_offline_scenarios(; split, seed)` 每次产生以下六例。所有道路是直线带状区域 `abs(y) < road_half_width`，默认半宽 6 m。

| 任务 | 数量 | 目的地/障碍 | 成功口径 |
| --- | ---: | --- | --- |
| `:route` | 3 | `goal=(30,0)`、`(30,3.5)`、`(30,-3.5)` | 穿过目标纵向位置，并满足横向和航向误差 |
| `:park` | 2 | `goal=(17,0)`、`(18,0)` | 到位且速度不高于 0.25 m/s |
| `:obstacle_stop` | 1 | `goal=(15,0)`；障碍圆盘 `(21,0,1.8)` | 在障碍前指定位置停稳，且没有碰撞 |

这里的左右路线是到相邻横向目标的几何恢复，不是道路交叉口转弯；障碍任务只验证提前停止，不验证绕障。参考策略从目标计算减速预算，已知障碍参与碰撞评测，没有学习感知能力。

固定场景种子默认 `20261021`。随机初始横向偏移的半幅在训练集是 0.12 m，在验证/测试集是 0.35 m；初始航向和速度也有固定种子的扰动。路线初速为 5–7 m/s，停车初速为 3–4 m/s，障碍任务为 5 m/s。`MersenneTwister(seed + offset)` 的 offset 为 train=0、validation=100000、test=200000，case ID 含 split、任务和 seed。

这保证固定 seed 下可重复，且不同 split 的 ID/初态分离；各 split 仍来自同一人工场景族，不能据此推断真实世界或广泛场景泛化能力。训练 helper 只接受 `:train`，测试和验证场景拒绝作为示范收集输入。每次扩大场景族或调参必须保留另一个未用于调参的测试集合。

`evaluate_paired(before, after, cases; seed=42)` 对两个策略使用相同 case、初态、动力学、终止规则及逐例随机种子 `seed+i`。支持 `policy(observation, rng)` 的策略会获得该例独立 RNG。所有失败对都保留在 `pairs`；不筛掉参考策略的失败，也不只比较双方成功的样本。改变 suite、seed、步长或安全包络后，应重新运行双方。

## 观测与动作接口

当前观测由 `offline_observation` 生成：

| 字段 | 含义 |
| --- | --- |
| `state` | `Vector{Float32}`，当前 `[x,y,heading,speed]`，单位 m、rad、m/s |
| `goal`, `route_id`, `task` | 静态目的地、现有 `ROUTE_MANEUVERS` 编码和任务 |
| `desired_speed`, `road_half_width` | 期望速度及已知道路宽度 |
| `obstacle` | `nothing` 或精确静态圆盘 `(x,y,radius)` |
| `dt`, `step`, `wheelbase` | 当前步长、步号及模拟轴距；闭环添加 `wheelbase` |
| `scenario_id`, `split`, `scenario` | 复现实验及生成训练标签的元数据；`scenario` 是不含未来状态/动作的不可变配置 |

观测不含 `gt_actions`、未来状态或专家命令。策略只应读取当前状态与静态条件。现有几何学习适配器明确排除 ID、split、scenario 和未来标签；专家未来动作块单独生成作为监督，不能拼入推理输入。输入状态会复制；保存的观测也在调用策略前复制，策略修改数组不会改动模拟状态或示范记录。

策略可以返回两个实数的 tuple/vector、矩阵 `[2,H]`、单样本张量 `[2,H,1]`，或含 `actions` 的 NamedTuple/Dict。批量 `[2,H,B>1]` 不属于单例闭环接口，会触发失效。动作是 `[steer_angle_rad, longitudinal_acceleration_mps²]`，不是转向角速度或加加速度。

结果中 `observations` 长度为 `steps`，`actions` 是执行后的 `Matrix{Float32}(2,steps)`，`states` 是包含初态的 `Matrix{Float32}(4,steps+1)`。动作已经过安全包络，不应将其误当模型未限幅输出。

## 动力学与安全包络

每个动作通过现有 `rollout_actions` 执行一次后轴自行车显式 Euler 步，默认轴距 2.7 m、步长 0.2 s：

```text
x_next       = x + dt * v * cos(heading)
y_next       = y + dt * v * sin(heading)
heading_next = heading + dt * v * tan(steer) / wheelbase
speed_next   = clamp(v + dt * acceleration, 0, speed_max)
```

只执行首动作、重新观测后再调用策略，属于 receding-horizon 闭环。没有真实执行器延迟、轮胎侧滑、摩擦约束、动力系统、道路坡度或车辆尺寸姿态模型。速度裁剪到非负，不能倒车；它也使该包装器与不裁剪速度的普通长块 `rollout_actions` 略有区别。显式 Euler 在制动到零的最后一步仍用该步初速更新位置。

`SafetyLimits` 默认值：

| 约束 | 默认值 |
| --- | ---: |
| 转角绝对值 | 0.45 rad |
| 加速度 | [-4, 2.5] m/s² |
| 转角变化率绝对值 | 0.7 rad/s |
| 纵向 jerk 绝对值 | 8 m/s³ |
| 速度上限 | 15 m/s |
| 简化自车圆盘半径 | 0.9 m |

`safe_action(candidate; previous, dt, limits)` 返回 `(action, valid, intervened, reason)`。正常动作先限幅，再施加转角速率/jerk 约束。缺失、形状错误或 NaN/Inf 动作会返回 `valid=false`，向零回转并施加最大制动。紧急制动优先于舒适性 jerk 限制，因此故障例的最大 jerk 可以超过正常上限。

缺失/非有限观测、缺失/非有限动作和策略异常均显式标记失败；模拟只执行一次失效制动步便终止。不能将该步解释为足够的实际停车过程或安全保证。`observation_transform` 用于注入缺失/NaN 测试；无效输入不会进入策略，记录中保留原始有限模拟观测供诊断，同时 `input_failure=true`。安全包络只能约束控制量，不能保证避碰或驶出道路前停车。

## 终止与计分

每一步的碰撞检测覆盖自车旧/新位置之间的线段，半径用 `obstacle_radius + ego_radius`；这能检测离散端点之间穿越障碍的情形。驶出道路以 `abs(y_next)+ego_radius > road_half_width` 判定。碰撞和驶出道路在任务成功之前判断；失效输入/策略即使恰好到达目标也不得成功。

- 路线任务：`x >= goal_x`、横向误差不大于 0.8 m、相对道路方向的航向误差不大于 0.25 rad。允许通过目标时仍有速度，纵向越过目标后的欧氏距离可能大于 0.8 m。
- 停车/障碍前停止：到目标的欧氏距离不大于 0.8 m、速度不高于 0.25 m/s、航向误差不大于 0.25 rad。两者都不记入 `route_success`。
- 路线最多 100 步，即 20 s；停车及障碍前停止最多 120 步，即 24 s。到时未完成就是 timeout。零碰撞的原地等待仍然失败。

逐 case 返回 `terminal`、任务成功、碰撞、越界、超时、输入/策略失效、动作干预次数、最终距离/速度、步数、进度、舒适度与延迟。路线进度是纵向完成比例；停止任务进度是 `1-剩余欧氏距离/初始欧氏距离`，均截断到 [0,1]。高进度不等于成功。

`summarize_closed_loop` 保留全部 case 为分母，分别返回 `route_cases/route_successes`、`parking_cases/parking_successes`、`obstacle_stop_cases/obstacle_stop_successes` 以及整体 `cases/successes`。失败计数可以重叠，例如故障制动那一步也发生碰撞。重复 ID、空 suite 会被拒绝，避免无意改变分母。

舒适度包括每例 `sqrt(mean(lateral_accel²))`（其中 `lateral_accel=v²*tan(steer)/wheelbase`）、最大绝对纵向 jerk、最大转角变化率。汇总横向加速度指标是每例 RMS 的算术平均，不是将所有步混合加权。延迟记录**每一次策略调用**的 median/p95/max 和计时调用数，不含模拟、包络、完整视觉流水线或设备同步；包括首次编译，不移除慢样本，输入故障导致零调用时返回 `missing`。这些数字是本地诊断，不代表实时性或无证据的性能提升。

## 已验证内容与边界

固定默认 seed 的几何参考控制器完成 6/6 case：路线 3/3、简化目标停车 2/2、障碍前停止 1/1，没有碰撞、驶出道路或超时。这是参考几何控制器在小型合成 suite 的成绩，不能归于学习模型，也不能推断现实安全性。学习前后结果、实际软件版本和完整命令由阶段报告记录。

测试覆盖动作/速率约束、缺失和 NaN 观测/动作、策略异常、失效显式计数、停车速度与位置合同、原地等待超时、扫掠碰撞、越界、动作块只执行首动作、随机种子成对复现、失败保留、split 分离及策略修改输入的隔离。

尚未验证：真实视觉/多传感器感知、动态车辆和行人、交通规则及交互、路口/环岛、真实道路导航、遮挡、空位发现、倒车泊车、摩擦和复杂车辆动力学、硬件实时性以及真实车辆控制。扩大这些能力需要实际数据、对应环境、独立测试集与新的验收合同。
