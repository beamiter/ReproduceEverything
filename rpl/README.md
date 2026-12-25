# RPL.jl

[Amazon FAR RPL](https://github.com/amazon-far/RPL/tree/1ca0250ba3745381cfbfb2b72ebcf55e995076da) 的独立 Julia 实现，面向 Unitree G1 的 29 个电机。可单独复制本目录。权重读取、网络前向、反向传播、训练循环、控制器和仿真调度均用 Julia 编写。推理不调用 Python、PyTorch、ONNX Runtime、MuJoCo 或其他项目。闭环物理仿真通过 Julia 的 `ccall` 调用原生 MuJoCo。

## 验证官方权重

在包含 `Project.toml` 的目录执行。测试环境为 Linux x86-64、Julia 1.12.6 和单线程 BLAS。权重字节按小端读取。首次运行需要安装 Julia 包，版本锁定见 `Manifest-v1.12.toml`。

```bash
export OPENBLAS_NUM_THREADS=1
julia --project=. -e 'using Pkg; Pkg.instantiate()'
export RPL_ROOT="$PWD/assets"
```

下载了带权重的压缩包即可直接运行下方推理命令。仅有源码时，先选择一种方式获取数据。资源脚本需要 Git 2.25 以上，目标目录必须尚不存在。也可以将 `RPL_ROOT` 设为带 Holosoma 子模块的官方仓库根目录。

```bash
# 完整数据，包括权重、G1 模型、场景、网格和 252 段动作
julia --project=. scripts/assets.jl "$RPL_ROOT"
# 只需网络推理时，可在新目录改用以下命令
# julia --project=. scripts/assets.jl "$RPL_ROOT" --models-only
```

```bash
julia --project=. scripts/infer.jl "$RPL_ROOT" holosoma
julia --project=. scripts/infer.jl "$RPL_ROOT" original
julia --project=. scripts/infer.jl "$RPL_ROOT" stairs_up
julia --project=. scripts/verify.jl "$RPL_ROOT"
```

`infer.jl` 默认使用 G1 站姿和 1.05 米等深平面。输出的 `joints` 为电机顺序，`action` 是 29 个网络输出，`targets` 为加上默认姿态后的目标关节角，单位为弧度。输出示例见 [example.json](results/example.json)。第三个位置参数可传自己的 JSON 文件，各字段均为扁平数组。

| 模型 | JSON 字段及长度 |
| --- | --- |
| `holosoma`、`original` 或本项目导出的 ONNX 路径 | `state` 575、`depth` 5184、`velocity` 2 |
| `stepping_stones_columns`、`slopes`、`stairs_up`、`stairs_down` | `state` 575、`scan` 160 |

`verify.jl` 读取原始权重，检查固定输入、批量与单帧一致性、地形路由和预先记录的闭环观测。误差达到 `5e-5` 或形状不符即失败。上楼和下楼的两个官方文件 SHA-256 相同，四条路由共三套不同的教师参数。

| 对照对象 | 样本 | 最大绝对误差 |
| --- | ---: | ---: |
| Holosoma 学生与官方 ONNX | 12 组固定输入 | 3.70e-6 |
| Original 学生与官方 ONNX | 12 组固定输入 | 2.81e-6 |
| 4 路教师动作与独立 PyTorch 前向 | 每路 12 组 | 4.77e-6 |
| 4 路教师上下身价值与独立 PyTorch 前向 | 每路 12 组 | 1.05e-5 |
| Holosoma 在闭环观测上的动作与官方 ONNX | 400 帧，11,600 个值 | 1.67e-6 |
| Original 在闭环观测上的动作与官方 ONNX | 400 帧，11,600 个值 | 2.15e-6 |

误差为向上取整的近似值。精确值、模型哈希见 [verification.json](results/verification.json)，数据构造见 [test/data](test/data/README.md)。独立对照使用 ONNX Runtime 1.32.0 和 PyTorch 2.16.0 CPU 生成的参考输出。闭环对照给两个运行时输入**同一帧**的传感器历史，衡量网络前向误差，不比较两个物理引擎的轨迹。

## Julia API

```julia
using RPL
root = ENV["RPL_ROOT"]
paths = RPL.checkpoint_paths(root)
net = RPL.load_student(paths.holosoma)
state = zeros(Float32, 575)
a = RPL.student_action(net, state, zeros(Float32, 5184), Float32[0.5, 0])
teachers = RPL.load_teachers(root)
b = RPL.expert_action(teachers[3], state, zeros(Float32, 160))
@assert size(a) == size(b) == (29,)
```

- 低层接口接受单个向量或每列一个样本。学生使用从旧到新的 5 帧 115 维状态。深度按 Julia 数组 `(48,27,2,2)` 的列主序展开，依次为宽、高、前后相机和时间，归一化到约 `[-0.5, 0.5]`。二维速度是命令速度。教师使用 16×10 高度扫描，y 变化最快。批量教师路由编号为 0 至 3。
- 在线使用 `p = RPL.DepthPolicy(net)`，每个控制周期调用 `RPL.control!(p, x, command, depth)`。71 维 `x` 依次为位置、wxyz 四元数、29 个关节角、世界系线速度和角速度、29 个关节速度。局部陀螺仪数据传 `local_angular=true`。从第 0 个周期开始每 5 个周期给一对 `48×27×2` 米制深度图，其余传 `nothing`。新回合执行 `RPL.reset_policy!(p)`。不同机器人各自维护历史。
- `load_student` 和 `load_expert` 只接受支持列表中的原始文件。Julia 从 ONNX 读取初始化张量，从 PyTorch ZIP 读取参数存储区，不执行 pickle。自训练学生通过 `RPL.export_student(path, net, template)` 保存，再用 `RPL.load_export(path; root)` 读取。仅支持两种已验证的官方图模板，检查图结构、元数据和有限值。

## 单帧性能与内存

控制器为每个机器人持有独立的 `RPL.StudentWorkspace`，复用相机、注意力和动作头的中间数组。多批次训练使用可微分的 `student_action`。单帧低分配接口把结果写入调用方的 29 维数组，权重更新无需重建工作区。

```julia
workspace = RPL.StudentWorkspace()
action = zeros(Float32, 29)
RPL.student_action!(action, workspace, net, state, zeros(Float32, 5184), Float32[0.5, 0])
```

```bash
julia --project=. scripts/benchmark.jl "$RPL_ROOT" 3
julia --project=. scripts/memory.jl "$RPL_ROOT" 8
```

[单线程实测](results/benchmark.json) 使用 Julia 1.12.6、默认优化级别、单线程 BLAS。两版学生分别回放 400 个已记录输入，预热后交替计时 3 遍。测量范围为网络前向，不含仿真、深度渲染或磁盘 I/O。不同机器和线程数的耗时可能不同。

| 网络 | 原单帧中位时间 | 复用工作区后 | 每帧分配量 |
| --- | ---: | ---: | ---: |
| Holosoma | 2.517 ms | 1.694 ms | 2,323,920 → 3,744 字节 |
| Original | 2.647 ms | 1.830 ms | 2,323,920 → 3,744 字节 |

每个工作区约 319 KiB。800 帧的 23,200 个输出与同机旧路径逐值相同。Linux 下保留 MuJoCo 动态库映射，按场景独立解析、编译和释放 XML 描述，避免反复卸载原生库时累积缓存。`memory.jl` 使用 Linux procfs 报告加载、关闭和垃圾回收后的 RSS，支持 glibc 的机器另外记录 `malloc_trim` 后的值。[连续重建 8 次](results/memory.json) 后，关闭场景的 RSS 从第 2 次起保持在 850 至 852 MiB。正常训练无需手动清理内存。

## G1 仿真与遥操作

需要完整资源与双精度 MuJoCo 3.3.x。完整压缩包附 Linux x86-64 的 3.3.7 动态库。源码用户请把 `MUJOCO_LIBRARY` 设为本机的库文件路径。

```bash
export MUJOCO_LIBRARY="$PWD/lib/libmujoco.so.3.3.7"
julia --project=. scripts/sim2sim.jl "$RPL_ROOT" holosoma 0.5 100
julia --project=. scripts/evaluate.jl "$RPL_ROOT"
julia --project=. scripts/teleop.jl "$RPL_ROOT" examples/gamepad.json original
julia --project=. scripts/eval_teacher.jl "$RPL_ROOT" 500 1 0.2
```

- 官方场景中的 PD 控制为 200 Hz，策略为 50 Hz，前后深度相机为 10 Hz。用 `mj_multiRay` 采样像素中心。仿真深度延迟 1 帧，蒸馏训练延迟 2 帧。每个学生分别测试站立、前进、后退、平台站立。8 次各 100 步全部完成。Holosoma 的前后位移为 +0.409 / −0.598 米，Original 为 +0.364 / −0.662 米。详见 [sim2sim.json](results/sim2sim.json)。每次 2 秒，未据此判断完整障碍赛道的通过率。
- [gamepad.json](examples/gamepad.json) 中每项表示连续若干个 50 Hz 周期的手柄状态，`key` 表示组合键，`ly`、`rx` 表示摇杆值。可调用 `RPL.operator_step!` 逐步输入事件。控制器在待机期间仍更新历史，按 30 Hz 解算双臂 IK，并根据启停状态选择伺服目标。异步来源可以传入最近的深度图和 `stale_s`、`failed`。深度失效或超过 0.5 秒时退出策略控制，须重新启动。示例执行记录见 [teleop.json](results/teleop.json)。
- [teachers.json](results/teachers.json) 记录旧版 `c716b96` 四路教师在蒸馏环境的 2,000 个控制步。种子 1，固定地形难度 0.2。8 个结束回合平均 205.75 步，其中 5 次动作片段到尾、1 次倾斜超限、2 次高度过低。另有 354 步来自统计结束时尚未完成的回合。该脚本在 4 个环境中连续运行，回合结束后自动重置。下方配对评估采用独立起始条件，两种统计口径不同。

## 踏石跌倒与跨地块行走

训练场景里的 G1 每只脚有四个半径 5 毫米的接触球。原先球心陷入高度场后，即使脚在起始平台回弹，接触力也可能向下。现在从同一份高度样本生成带垂直侧壁的实体碰撞箱。只有四角都高于坑底的网格才支撑脚底。先生成一整块起始平台，再合并周围共面的区域，避免每 5 厘米一条碰撞接缝。每个场景的坑底、过渡带和石面使用同一份随机摩擦系数。

`TrainingEnv` 在踏石上沿前后方向各加载一块相邻地形，地块中心相距 9 米，中间保留官方的 1 米平地。物理碰撞、教师高度扫描、双相机深度和足底奖励共用这张局部地图。单独构造 `RPL.Terrain(:stepping_stones_columns)` 仍得到 8 米见方的地块，加 `neighbors=true` 可得到 520 × 160 的连续网格。坡道、楼梯和官方演示场景保持原有碰撞设置。

在[踏石配对评估](results/stones/README.md)中，原先的 12 组教师回合从跌倒 7 次降到 0 次。另取 32 组未用于选方案的种子，难度 0.2，跌倒从 22 次降到 0 次。11 组在平台外承重后正常结束。其余样本包括零速指令和较短的动作片段，不能把未跌倒率当作整段地形通过率。

```bash
julia -O0 --project=. scripts/assess.jl "$RPL_ROOT" teachers 12 1 0.2 stepping_stones_columns > stones.json
julia -O0 --project=. scripts/assess.jl --compare results/stones/course/teachers-12-1-0.2.json stones.json
julia -O0 --project=. scripts/assess.jl --compare-centers results/stones/heightfield/teachers-12-1-0.2.json stones.json
```

### 等时长、定速度的跨地块测试

用 `--crossing VX` 评估前进或后退。每回合从片段第 0 秒开始，连续发出 500 个相同的行走指令，保留随机出生位姿、速度、手部载荷和相机噪声。只测踏石，速度单位为米/秒，要求 `0 < |VX| <= 1`。需要能读出足力的 Linux x86-64 双精度 MuJoCo 3.3.7。

```bash
julia -O0 --project=. scripts/assess.jl --crossing 0.8 "$RPL_ROOT" teachers 4 369 0.2 > teacher.json
julia -O0 --project=. scripts/assess.jl --crossing 0.8 "$RPL_ROOT" holosoma 4 369 0.2 > student.json
julia -O0 --project=. scripts/assess.jl --compare teacher.json student.json
```

跨地块通过数 `total.crossed` 要求走满 10 秒、全程未跌倒、结束时骨盆沿指令方向越过 5.2 米线，且左右脚都曾在这条线外承重。相邻地块从约 5 米处开始。两份同向报告配对后，`gained_crossings` 和 `lost_crossings` 分别统计新增和丢失的通过回合，与跌倒数分开。比较时会按逐回合记录重算汇总，拒绝重复的地形与种子组合、未知终止原因、汇总矛盾和混用两种测试模式。详见[双向跨地块实测](results/stones/crossing/README.md)。

## 教师策略的配对评估

```bash
julia -O0 --project=. scripts/assess.jl "$RPL_ROOT" teachers 8 1 0.2 > current.json
julia -O0 --project=. scripts/assess.jl --compare-centers results/paired/baseline.json current.json
julia -O0 --project=. scripts/assess.jl "$RPL_ROOT" teachers 4 33 0.2 > holdout.json
julia -O0 --project=. scripts/assess.jl --compare-centers results/paired/baseline-holdout.json holdout.json
```

`assess.jl` 每次独立启动一个随机环境，只记录首个回合。参数依次为资源目录、模型、每种地形的回合数、起始种子、难度、可选地形名。筛选地形后，路由和种子保留四地形评估中的原位置。可将 `teachers` 替换为 `holosoma`、`original` 或 Julia 导出的学生 ONNX。对照脚本核对地形和动作片段哈希、片段起点、指令及随机种子，遇到不匹配的数据直接报错。两份报告都有初始状态摘要时，还核对 71 个位置和速度分量的摘要。`--compare` 要求全图相同，`--compare-centers` 用于对比单块与扩展地图，核对中心 8 米地块并报告全图发生变化的回合数。脚本按原顺序比较。达到时间上限或自然到达动作片段末尾记为未跌倒，完成一段短动作不代表走完 500 步或跨越整片地形。

[历史逐回合记录](results/paired/) 对比提交 `5de678b` 和 `c716b96`，采用同一份评估脚本和同一组官方教师。固定难度 0.2，所有回合启用训练随机化。两版的训练模型、初始高度和速度分布发生了变化，所以这是对整体训练环境的比较。初始的地形、动作片段、相位与指令配对相同，后续扰动和轨迹可以不同。

| 评估组 | `5de678b` 跌倒 | `c716b96` 跌倒 | 平均持续步数 | 避免跌倒 | 新增跌倒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 参数选择，种子 1 至 32 | 15 / 32 | 12 / 32 | 158.47 → 189.56 | 8 | 5 |
| 独立验证，种子 33 至 48 | 9 / 16 | 7 / 16 | 122.13 → 183.94 | 3 | 1 |

在同一版训练 G1 和重置逻辑下，前 32 组分别测试 MuJoCo 默认接触、演示场景的地面接触参数、椭圆摩擦锥三种设置。跌倒次数依次为 17、15、12，故选用椭圆摩擦锥、切向阻抗比 10 和 10 ms 接触时间常数。第二组未参与选择。该组坡道和下楼的跌倒次数下降，上楼持平，踏石从 3/4 增至 4/4。样本较少，不能据此判断在其他场景的表现。

训练时采用 Holosoma 的 G1 rev 1.0 质量、惯性和关节位置，移除演示用的双手固定负载。未随机化时训练模型质量为 33.34 kg，演示场景为 40.11 kg。两版官方学生在演示场景的 8 条短轨迹保持一致。重置时从中心 1 平方米内的最高点计算出生高度，随机化初始六维速度。终止帧仍参与价值自举，不写入下一回合继承的观测历史。

## 训练与断点

```bash
julia -O0 --project=. scripts/train.jl stairs "$RPL_ROOT" runs/stairs \
  --init=official --iterations=2 --steps=8 --epochs=1 --minibatches=2 --seed=42 --save-every=1
julia -O0 --project=. scripts/train.jl distill "$RPL_ROOT" runs/distill \
  --init=official --iterations=2 --steps=8 --epochs=1 --minibatches=2 --seed=42 --save-every=1
julia -O0 --project=. scripts/train.jl distill "$RPL_ROOT" runs/resumed \
  --resume=runs/distill/trainer.jls --iterations=1 --steps=6 --epochs=1 --minibatches=2
julia --project=. scripts/infer.jl "$RPL_ROOT" runs/resumed/student.onnx
```

- `stairs`、`stones` 和 `slopes` 用 PPO-MA 更新上下身策略及价值网络，包含分支 GAE、超时自举、对称损失、梯度裁剪和 KL 自适应学习率。`distill` 让学生采样，按地形调用专家打标签，用 DAgger-MA 更新相机 CNN、4 层 Transformer 和上下身动作头。
- 默认从随机网络开始。`--init=official` 用官方参数新建优化器。蒸馏默认使用官方教师，传 `--teachers=runs` 可读取 `runs/{stones,slopes,stairs}/trainer.jls`。默认每路一个环境，`--copies=5` 时按 7、3、5、5 分配。输出目录必须是新路径。
- 训练保存 `config.json`、`history.jsonl`、`trainer.jls`，蒸馏另存 `student.onnx`。只加载可信来源的 Julia 序列化文件。短训练记录见 [results](results/)，`before` 和 `after` 是同批样本更新前后的误差。

### 地形课程与可复现续训

```bash
julia -O0 --project=. scripts/train.jl stairs "$RPL_ROOT" runs/course \
  --init=official --difficulty=auto --iterations=2 --steps=8 --epochs=1 --minibatches=2
julia -O0 --project=. scripts/train.jl stairs "$RPL_ROOT" runs/continued \
  --resume=runs/course/trainer.jls --iterations=1
julia -O0 --project=. scripts/eval_teacher.jl "$RPL_ROOT" 500 1 auto
```

- 设置 `--difficulty=auto` 启用官方按动作剩余时间调整的十级地形。初始等级在 0 到 2 中抽取，难度等于等级除以 10。回合超时或动作自然结束且离地形中心超过 2.5 米才升级。未升级时，若距离小于指令速度与片段起始剩余时长乘积的一半，则降级。通过第 9 级后重新抽取等级。重返同一等级时，地形与机器人随机化参数均可复现。日志记录当前等级、最高等级及累计升降次数。默认 `--difficulty=0.2` 保持固定，便于对照。
- 完整断点保存优化器、模型、环境与随机数流、当前动作参考、延迟帧和观测历史、地形课程，以及含求解器热启动信息的 MuJoCo 积分状态。加载时重新创建原生对象。只在同一 Julia、依赖、MuJoCo、资源与计算配置中验证过逐值复现。新断点默认沿用上次的采样和优化参数，可显式调整步数、批次数和更新轮数。
- 新断点记录每个仿真世界的碰撞模型和全图摘要。使用旧高度场或单地块碰撞箱的踏石断点（包括含踏石的蒸馏任务）时，请在 `--resume` 后加 `--fresh-episodes=true`，保留模型和优化器，从新回合开始。旧版纯坡道和楼梯的完整断点可直接续训。
- 需要更换种子、仿真难度、随机化或环境数时，在 `--resume` 后附加 `--fresh-episodes=true`。此时沿用网络与优化器，仿真回合按本次命令的参数重新开始。旧版断点缺少仿真状态，会给出提示并新开回合。训练参数里自定义教师目录的路径需要在恢复时仍然可用。

[旧版课程评估记录](results/teachers-auto.json) 来自 `c716b96`，包含 4 个环境各 500 步。踏石和坡道各降一级，未出现升级。升降级分支均有单元测试，真实训练能否持续升级仍待长程验证。

## 测试与范围

本次双向跨地块实验通过 757 项无外部资源测试，另用官方资源运行 `test/assessment.jl` 和 `test/terminal.jl`，通过 159 项。两组有重叠。[此前的测试记录](results/tests.txt)包含当时的完整回归 1296 项和独立入口检查 43 项。[续训对照](results/continuation.json) 从第 1 轮断点重跑第 2 轮，楼梯 PPO 和学生蒸馏的指标与连续运行逐字相同，学生 ONNX 也逐字节一致。

```bash
# 只运行无需资源的测试
env -u RPL_ROOT -u MUJOCO_LIBRARY julia -O0 --project=. test/runtests.jl
# 已按上文设置 RPL_ROOT 和 MUJOCO_LIBRARY 时运行完整回归
julia -O0 --project=. test/runtests.jl
# 额外执行四种训练任务、保存恢复、导出重载和闭环仿真
julia -O0 --project=. test/entrypoints.jl
```

当前实现覆盖官方训练、蒸馏、权重推理和无窗口仿真的主要流程。训练采用 CPU MuJoCo 的踏石碰撞箱、坡道和楼梯高度场，以及 Julia 地形深度采样，接触、摩擦、传感器和训练地形与 IsaacGym / PhysX / Warp 存在差异。足部接触力读取仅在通过布局检查的 Linux x86-64 双精度 MuJoCo 3.3.7 上启用，其他版本会跳过相关奖励。未实现官方多 GPU 通信、Unitree DDS、独立共享内存相机进程、图形窗口和真机驱动。训练验证覆盖短程更新与恢复，尚未验证长程收敛或真机效果。

基于 [RPL](https://github.com/amazon-far/RPL) 的版本 `1ca0250` 和 [Holosoma](https://github.com/amazon-far/holosoma) 的版本 `91647ee`。来源和授权见 [NOTICE](NOTICE) 与 [LICENSE](LICENSE)。
