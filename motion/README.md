# MotionControl · G1 运控

[SuperMimic](src/supermimic/)、[Watch Your Step（WYS）](src/watch_your_step/) 和 [Terrain-Grounded Imagination（TGI）](src/terrain_grounded_imagination/) 从 `LifeAI.jl` 的 `7150222` 迁入。TGI 复用 SuperMimic 的骨架与 WYS 的落脚预测器。三套接口由独立 Julia 包 `MotionControl` 提供，运行时无需原仓库。

| 任务 | Julia 模块 | 入口 |
| --- | --- | --- |
| 原生 Julia 浮动基座动力学、接触、离散伴随与 NablaMimic | `MotionControl.NablaEngine` | [双连杆示例、G1 梯度核验与跨引擎回放](notes/nablaengine.md) |
| 纯 Julia 生成动作、G1 站立反馈和抗扰测试 | `NablaEngine`、`Mimic.G1Balance` | [四组对照、质心诊断与原生偏置微调](notes/balance.md) |
| NablaMimic 有限窗口训练、策略漂移和末轮验证 | `Mimic.nabla_iteration!` | [30 轮对照与跨引擎回放](notes/stability.md) |
| NablaMimic 在线策略、权重平均和离线重建 | `Mimic.deploy` | [60 轮对照与长动作回放](notes/averaging.md) |
| 多动作验证、历史快照选优与跨引擎测试 | `nabla_select.jl` | [均值、最低分和 8 至 12 秒动作](notes/selection.md) |
| 全身动作跟踪、训练与策略回放 | `MotionControl.SuperMimic` | [训练与基准](notes/supermimic.md) |
| InstantTrack、BlinkMimic、XMimic v1/v2、XSoma v1/v2、∇Mimic 全规模训练 | `MotionControl.Mimic.XLA` | [GPU 训练与官方评测](xla/README.md) · [DSW 实测](xla/RESULTS.md) |
| InstantTrack、BlinkMimic、XMimic 和 ∇Mimic 跟踪实验 | `MotionControl.Mimic` | [训练、复测及局限](notes/mimic.md) |
| 多动作均衡重置、验证集选优、多教师策略蒸馏和连续速度指令 | `MotionControl.Mimic`、`MotionControl.XSoma` | [合成动作生成、G1 闭环实验与结果](notes/multiclip.md) |
| 按难度采样、DAgger、CEM 输出偏置微调与 XSoma 渐进指令 | `MotionControl.Mimic`、`MotionControl.XSoma` | [长动作跟踪和多种子回放](notes/refinement.md) |
| XSoma 粗糙地形速度控制 | `MotionControl.XSoma` | [无参考动作的训练](scripts/xsoma.jl) |
| 落脚预测、地形扫描与 G1 动作 | `MotionControl.WatchYourStep` | [单帧及批量推理](scripts/watch_your_step.jl) |
| 地形接触、可微动力学与想象轨迹 | `MotionControl.TerrainGroundedImagination` | [行走、离线拟合与冻结模型评估](notes/g1_rollout.md) |

## 安装与测试

以下命令均在 `ReproduceEverything/motion` 目录运行。在 DSW 上可先按下节配置 `PATH` 和 `JULIA_DEPOT_PATH`。使用 Julia 1.12，依赖锁定于 [Manifest-v1.12.toml](Manifest-v1.12.toml)。CPU 测试使用合成输入，可在安装依赖后离线运行。GPU 训练和 SuperMimic 基准使用[单独锁定的 Reactant、Lux 与 Enzyme 环境](benchmarks/Project.toml)。

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=. -e 'using MotionControl; @show SuperMimic NablaEngine WatchYourStep TerrainGroundedImagination'
julia --startup-file=no --project=. test/runtests.jl
```

已有调用代码可把 `using LifeAI.SuperMimic` 改为 `using MotionControl.SuperMimic`，另外两套模块同理。若在同一文件中使用两个策略，建议仅 `using MotionControl`，并写出 `SuperMimic.policy_action` 或 `WatchYourStep.policy_action`。

## 在 DSW 复现 G1 仿真

工作空间可复用现成的 Julia 安装、依赖缓存、MuJoCo 3.3.7 和演示权重。每次运行创建独立输出目录。其他环境可安装 `python3 -m pip install -r requirements-mujoco.txt`，再自行指定 `PYTHON`、`XML` 和 `DEMO`。

```sh
BASE=/jfs/application/user/bgl
cd "$BASE/ReproduceEverything/motion"
export PATH="$BASE/envs/lifeai/julia-1.12.6/bin:$PATH"
export JULIA_DEPOT_PATH="$HOME/.julia:$BASE/envs/lifeai/depot:"
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
ASSETS="$BASE/models/lifeai-oracles"
export PYTHON="$ASSETS/g1-tgi-new-seeds.5KfRKXkp/venv/bin/python"
export XML="$ASSETS/terrain-grounded-imagination-julia.lme3h1Gi/g1_kinematics.xml"
DEMO="$ASSETS/watch-your-step-julia.6exsXG4P/demo.safetensors"
mkdir -p runs
OUT=$(mktemp -d runs/g1.XXXXXXXX)
"$PYTHON" scripts/g1_mujoco_rollout.py "$XML" "$DEMO" "$OUT" --julia julia
"$PYTHON" scripts/verify_g1_rollout.py "$OUT"
julia --startup-file=no -O1 --project=. scripts/evaluate_g1_tgi_rollout.jl \
  "$XML" "$OUT/trajectory.jsonl" "$OUT/tgi-eight-step.json" "$OUT/model.jls"
```

默认运行平地、三级台阶和单次落差各 6 回合。可与 [18 回合基线](benchmark_results/g1_mujoco_rollout/summary.json) 和 [八步预测结果](benchmark_results/g1_mujoco_rollout/tgi-eight-step.json) 核对。仿真中 WYS 使用实测状态控制机器人，TGI 使用记录的动作序列做离线预测。原始轨迹、权重和 MJCF 模型保存在仓库之外。

## SuperMimic 训练与旧策略回放

Julia 序列化会保存包与类型的标识。对自己生成或信任的旧版 v1 `.jls` 策略，在新进程中运行一次转换，再用新文件回放。转换器临时解析旧模块名，不需要加载原项目，且拒绝覆盖已有文件。WYS 的 safetensors 及 TGI 脚本保存的参数文件可直接使用。

```sh
julia --startup-file=no --project=. scripts/convert_supermimic_policy.jl old-policy.jls runs/policy.jls
```

SuperMimic 训练需要带网格的 mjlab G1 模型、匹配的参考运动 NPZ 和原生 MuJoCo 动态库。上面 TGI 的运动学 XML 用于行走与预测。模型来源、采样率与关节顺序见 [SuperMimic 说明](notes/supermimic.md)。

当前 DSW 实例的 `/tmp/lifeai-supermimic-assets` 有一份 60 Hz HandsUp 示例。该目录随实例变化，可将 `G1_XML` 和 `MOTION_NPZ` 换成自己的路径。沿用上节的 `PYTHON` 和 `OUT`。

```sh
G1_XML=/tmp/lifeai-supermimic-assets/xmls/g1.xml
MOTION_NPZ=/tmp/lifeai-supermimic-assets/handsup-60hz.npz
export MUJOCO_LIBRARY=$("$PYTHON" -c 'import mujoco, pathlib; print(next(pathlib.Path(mujoco.__file__).parent.glob("libmujoco.so.*")))')
for task in gencoord maxcoord; do
  julia --startup-file=no -O1 --project=. scripts/supermimic.jl train \
    --task "$task" --smoke --iterations 3 --eval-steps 25 --xml "$G1_XML" \
    --fps 60 --motion-joint-order model --checkpoint "$OUT/$task.jls" "$MOTION_NPZ"
done
```

### 跟踪变体与 XSoma

不需要动捕文件也可以运行[多动作训练实验](notes/multiclip.md)。生成三条带关节名的参考动作，用左右臂动作训练四种跟踪器，在双臂动作上比较检查点，再将两位教师蒸馏为一个学生。只想先验证蒸馏接口时，可直接运行 `julia -O0 --startup-file=no --project=. scripts/mimic_distill.jl`，无需安装 MuJoCo。

在上面的 DSW 环境中，另设 `export JULIA_NUM_THREADS=4`，然后用 [Mimic 脚本](scripts/mimic.jl)训练动作跟踪，用 [XSoma 脚本](scripts/xsoma.jl)训练速度控制。后者只需机器人模型和 MuJoCo，训练时不读取参考动作。两者都会将部署策略保存后重新加载，核对回放并输出 `report.json`。[方法、实测结果及可复现命令](notes/mimic.md)列出了短窗口与长窗口各自的终止情况。

## Watch Your Step

`MotionControl.WatchYourStep` 在 Julia 中实现官方 G1 演示策略的单步推理。70 维本体状态预测左右脚的下一落点，按官方点阵规则采样两个 `7×7` 地形补丁，组成 201 维 actor 输入并输出 29 维关节动作。 [ETH Zürich 官方实现](https://github.com/leggedrobotics/foothold-prediction-model/tree/284555bddc9ef4817d82be0a3f6491fbe7a32af4)

```bash
python3 -m pip install -r requirements-export.txt
python3 scripts/export_watch_your_step.py foot_model_29502.pt model_30000.pt demo.safetensors --oracle frames.json
julia --project=. scripts/watch_your_step.jl demo.safetensors frames.json actions.json
julia --project=. test/watch_your_step/runtests.jl
```

已有 `demo.safetensors` 时可跳过转换。转换脚本只用于可信的上游权重。Julia 接收同一关节顺序的本体状态、上步动作、世界系射线命中高度，以及机体和传感器位姿。四元数采用 `[w,x,y,z]`，雷达点阵为 `33×21`，X 索引变化最快。`g1_joint_targets` 可将 actor 输出转成相对默认姿态的关节位置目标。

`foothold_training_samples` 从仿真回放生成严格未来的同脚接触标签，并在回合重置处隔离数据。`fit_foothold_predictor` 用 Julia 的 Adam 和 Huber 损失重新训练预测器。`should_refit_footholds` 给宿主训练循环提供重拟合时机。当前验证覆盖演示权重推理和独立 FPM 拟合，采集回放和更新 PPO 策略由仿真训练器提供。

## Terrain-Grounded Imagination

`MotionControl.TerrainGroundedImagination` 实现 Unitree G1 的 2.5D 世界模型。可微高度图提供 68 维动力学输入和 40 维 critic 扫描。双足接触力经由关节雅可比映射到广义力，加入自由运动增量。想象 rollout 在预测足底落到支撑不足的地面时切换到下一状态的 critic 估值。 [ETH Zürich 官方实现](https://github.com/leggedrobotics/terrain-grounded-imagination/tree/ac75a3233f4fcdffb9d677be9d7284fb801a7619/tgi)

先用环境变量 `XML` 指定 29 关节 G1 运动学 XML，再从 `julia --project=.` 运行下例。

```julia
using Random, MotionControl.TerrainGroundedImagination

g1 = load_g1_kinematics(ENV["XML"])
terrain = TerrainFeatures(HeightMap(zeros(Float32, 80, 80), (-2f0, -2f0), 0.05f0))
wm = setup_impulse_world_model(Xoshiro(42), g1.kinematics.joint_mask)
state = zeros(Float32, 71, 1)
state[3:4, 1] .= (0.793f0, 1f0)
state[8:36, 1] .= g1.kinematics.task.neutral_position
action, command, conditioning = zeros(Float32, 29, 1), zeros(Float32, 3, 1), zeros(Float32, 9, 1)
observation = grounded_policy_observation(terrain, g1.kinematics, state, action, command, g1.joint_order)
next = grounded_step(wm.model, wm.parameters, terrain, g1.kinematics, state, action, action, conditioning)
```

状态、动作及特征采用 `特征 × 批次`，四元数采用 `[w,x,y,z]`。`grounded_policy_observation` 可接入 Watch Your Step 的 FPM 检查点，输出 99 维本体观测和 102 维落点扫描。使用 `Policy(hist=1)` 匹配官方 G1 2.5D 训练的单帧 actor，并通过 `grounded_critic_features` 构建 198 维 critic 输入。`supervised_rollout_loss` 接收仿真回放，`imagine_rollout` 接收策略、世界模型、奖励和 critic 回调。`grounded_reward` 提供官方软终止和每步奖励。仿真数据采集和训练循环由宿主提供。上例使用初始世界模型参数。

```bash
julia --project=. test/terrain_grounded_imagination/runtests.jl
```

DSW 的连续行走评测覆盖平地、三级台阶和单次落差。18 个回合保存了逐步状态、动作和接触力，供 TGI 拟合和八步留出验证。 [G1 行走和预测结果](notes/g1_rollout.md)

在另行仿真的 36 个新回合里，使用当前和上一步记录动作估计双脚接触，垂直力平均绝对误差从线性回归的 19.09 N 降至 9.17 N。该结果用于离线对照，依赖同步的反馈动作。[冻结模型与复核](notes/g1_rollout.md#从记录动作估计双脚接触和垂直力)

## 许可

保留上游许可与各文件中的来源说明。SuperMimic 使用 [Apache-2.0](src/supermimic/LICENSE)，[WYS](src/watch_your_step/LICENSE) 和 [TGI](src/terrain_grounded_imagination/LICENSE) 使用 MIT 许可。
