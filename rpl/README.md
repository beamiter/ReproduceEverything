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
- [teachers.json](results/teachers.json) 记录四路教师在蒸馏环境的 2,000 个控制步。种子 1，固定地形难度 0.2。12 个结束回合平均 124.5 步，其中 1 次动作片段到尾、7 次倾斜超限、4 次高度过低。另有 506 步来自统计结束时尚未完成的回合。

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
- 训练保存 `config.json`、`history.jsonl`、`trainer.jls`，蒸馏另存 `student.onnx`。只加载可信来源的 Julia 序列化文件。恢复时沿用模型、优化器和迭代计数，仿真回合和随机数流重新开始。短训练记录见 [results](results/)，`before` 和 `after` 是同批样本更新前后的误差。

## 测试与范围

```bash
# 只运行无需资源的测试
env -u RPL_ROOT -u MUJOCO_LIBRARY julia -O0 --project=. test/runtests.jl
# 已按上文设置 RPL_ROOT 和 MUJOCO_LIBRARY 时运行完整回归
julia -O0 --project=. test/runtests.jl
# 额外执行四种训练任务、保存恢复、导出重载和闭环仿真
julia -O0 --project=. test/entrypoints.jl
```

当前实现覆盖官方训练、蒸馏、权重推理和无窗口仿真的主要流程。训练采用 CPU MuJoCo 高度场和 Julia 地形深度采样，接触、摩擦、传感器和训练地形与 IsaacGym / PhysX / Warp 存在差异。地形难度按运行参数固定。足部接触力读取仅在通过布局检查的 Linux x86-64 双精度 MuJoCo 3.3.7 上启用，其他版本会跳过相关奖励。未实现官方多 GPU 通信、Unitree DDS、独立共享内存相机进程、图形窗口和真机驱动。训练验证覆盖短程更新与恢复，尚未验证长程收敛或真机效果。

基于 [RPL](https://github.com/amazon-far/RPL) 的版本 `1ca0250` 和 [Holosoma](https://github.com/amazon-far/holosoma) 的版本 `91647ee`。来源和授权见 [NOTICE](NOTICE) 与 [LICENSE](LICENSE)。
