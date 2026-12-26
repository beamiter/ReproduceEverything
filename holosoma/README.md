# Holosoma.jl

在 Julia 中复现 [Amazon FAR Holosoma](https://github.com/amazon-far/holosoma/tree/efd76761bf77f864c73b54a09486c882d87638d5) 的人形机器人策略、MuJoCo 闭环、小规模训练和动作重定向。六个官方 ONNX 直接放在 [models](models/) 中。推理、控制、梯度、优化器和权重导出都用 Julia 编写。仿真和重定向通过 C 接口调用 MuJoCo。

![同一段舞蹈的两套 G1 策略，时钟相差两秒](results/dance.png)

## 先运行一个策略

使用 Linux x86-64、Julia 1.12.6，在本目录运行。基础推理仅首次安装 Julia 依赖需要联网。下载的 Linux 离线包可直接使用其中的 `bash run.sh` 代替 `julia --project=.`，详见包内 QUICKSTART。

```sh
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/infer.jl g1_ppo
julia --project=. scripts/infer.jl dance_fastsac
julia --project=. test/runtests.jl
```

命令输出模型摘要、关节顺序、观测、动作、目标角和可选的参考帧。可选第二参数是包含 `obs` 数组和零起点整数帧 `t` 的 JSON 文件。未提供文件时使用默认姿态，行走指令为前进 0.5 m/s。

| 任务 | 模型名 | 输入维数 | 输出 |
|---|---|---:|---|
| Unitree G1 速度跟踪 | `g1_ppo`、`g1_fastsac` | 100 | 29 个动作 |
| Booster T1 速度跟踪 | `t1_ppo`、`t1_fastsac` | 100 | 29 个动作 |
| G1 全身动作跟踪 | `dance_ppo`、`dance_fastsac` | 154 | 29 个动作、参考关节位置和速度、躯干位置与方向 |

```julia
using Holosoma
p = load_policy(:g1_fastsac)
a = predict(p, zeros(Float32,100,8))   # 每列一个样本
c = Controller(p)
s = [0.;0;.757;1;0;0;0;Holosoma.home(p);zeros(35)]
u = control!(c,s,(.5,0.,0.))          # 前向、侧向、偏航角速度
reset!(c)                               # 清空上一动作和步态时钟
reference(load_policy(:dance_ppo),100)  # t=2 秒
```

- [模型读取](src/policy.jl) 会先检查完整文件的 SHA-256。读取器只支持这六个小端 Float32 导出。PPO 使用 ELU，FastSAC 使用观测归一化、LayerNorm、SiLU、tanh 和逐电机仿射变换。两者的隐藏层宽度均为 512、256、128。
- [控制器](src/control.jl) 接受 `[qpos; qvel]` 共 71 个值，根四元数采用 wxyz，ONNX 参考采用 xyzw。观测项按上游字母序排列。步态周期为 1 秒，静止时双脚相位均为 π，重新行走时复位。舞蹈用腰部三轴姿态求躯干朝向，消除初始偏航差，沿用上一次网络返回的参考帧。
- 速度跟踪动作乘 0.25。PPO 舞蹈按关节缩放，FastSAC 舞蹈采用[官方 C++ 部署说明](https://github.com/amazon-far/holosoma/blob/efd76761bf77f864c73b54a09486c882d87638d5/src/holosoma_inference/holosoma_cpp/README.md#run)给出的 1.0。后者若回退到默认关节缩放，本机在 4.38 秒跌倒。动作绝对值限制为 100，PD 增益来自 ONNX，力矩按 MJCF 约束。

## 复跑仿真

[资源脚本](scripts/assets.jl) 使用 Git 和 tar 导出固定提交的模型、网格、攀爬数据和许可证。目标目录须尚不存在。若已有含该提交的官方 Git 仓库，可把仓库路径作为第二个参数。也可以直接将 `HOLOSOMA_ROOT` 指向该仓库。仿真需要双精度 MuJoCo 3.3.x，实测使用 3.3.7。下面用 Python wheel 取得共享库。

```sh
julia --project=. scripts/assets.jl assets
export HOLOSOMA_ROOT="$PWD/assets"
python3 -m pip install mujoco==3.3.7
export MUJOCO_LIBRARY="$(python3 -c 'import mujoco,pathlib; print(pathlib.Path(mujoco.__file__).parent/"libmujoco.so.3.3.7")')"
julia --project=. -O1 test/runtests.jl
julia --project=. scripts/evaluate.jl runs/closed
```

设置以上两个环境变量会开启闭环测试。评测写出每帧仿真状态、指令、观测、动作、目标角和参考动作。每个命令请选择新的输出目录。也可使用 `Simulator(p)`、`state(s)`、`advance!(s,target)`、`rollout(s;steps=500,command=t->(.5,0.,0.))`，结束后调用 `close(s)`。仿真时钟固定为 200 Hz，每 4 步更新一次策略，期间每步重算 PD 力矩。起点为默认站姿，根高分别为 0.757 和 0.676 米，不用吊架或硬件桥。

### 本机测量

[六次闭环](results/simulation.json)均执行到预定终点。跌倒判据为根高低于 0.38 米，或机身局部 z 轴与世界竖直方向的点积小于 0.3。四次速度测试各 14 秒，依次站立、前进、侧移、转弯、后退和停车。下表报告含切换过程的均方根误差，速度投影到偏航坐标系，偏航角速度使用基座陀螺仪 z 轴量。

| 模型 | 前向 m/s | 侧向 m/s | 转速 rad/s |
|---|---:|---:|---:|
| G1 PPO | 0.179 | 0.189 | 0.137 |
| G1 FastSAC | 0.150 | 0.147 | 0.147 |
| T1 PPO | 0.157 | 0.151 | 0.103 |
| T1 FastSAC | 0.142 | 0.133 | 0.084 |

| 舞蹈模型 | 帧数 | 时长 | 关节 RMSE | 躯干方向 RMSE |
|---|---:|---:|---:|---:|
| G1 PPO | 6,574 | 131.48 s | 0.131 rad | 0.062 rad |
| G1 FastSAC | 6,774 | 135.48 s | 0.167 rad | 0.119 rad |

参考帧号从 0 开始，超出片段后保持末帧。舞蹈指标对比每步更新后的姿态和该次网络返回的参考。两套参考起止不同，视频将 68 秒和 70 秒附近的舞蹈片段并排显示。每项只有一个起点，结果不支持鲁棒性排名。

[独立对照](results/parity.json)在 16,148 帧上用 SciPy 从实测状态重建观测，用 ONNX Runtime 对同一观测计算 468,292 个动作值。最大动作绝对误差 6.68×10⁻⁶，参考帧的四种输出全部匹配。此处复用上一帧实际动作以隔离浮点误差，未比较两个独立仿真器的长期轨迹。[固定样本](test/golden.json)另含每个策略 8 个探针，覆盖末帧与超界保持。

## 用 CPU 训练

```sh
julia --project=. -O1 scripts/train.jl g1_ppo runs/ppo 3
julia --project=. -O1 scripts/train.jl g1_ppo runs/resume 2 runs/ppo/trainer.jls
julia --project=. -O1 scripts/train.jl g1_fastsac runs/random 3 --random
julia --project=. -O1 scripts/benchmark_train.jl runs/training
```

每轮在 MuJoCo 中采集 128 步，跌倒时从默认姿态重置，训练前后各测试最多 250 步。支持六个策略。默认从官方策略开始，价值网络和优化器重新初始化。使用 `--random` 会清空已学习的归一化统计和网络参数，重新初始化策略，保留机器人配置、动作尺度和动作参考。每次输出 `training.json`、`actor.onnx` 和 `trainer.jls`。后者包含模型、优化器、样本池和随机数状态，仅反序列化本人可信的本地断点。导出的 ONNX 可交给 ONNX Runtime，原始模型读取入口仍严格校验发布文件。

- [PPO](src/learning.jl) 计算 GAE，区分摔倒和采样截断。折扣 0.99、λ 为 0.95、比率裁剪区间 0.8 至 1.2，每轮 4 次全批更新。
- FastSAC 使用双分布价值网络，每个包含 101 个支撑点，范围为 −20 至 20。对各自的目标分布做 Bellman 投影，演员取两个期望值均值。使用可微高斯采样、tanh 密度修正、自动温度、8,192 步回放和软更新。每轮更新价值网络 8 次、策略 2 次。
- 这是单环境 CPU 实验。价值网络缩小到 128、64、32，探索方差按关节学习，不依赖状态。使用简化速度或姿态跟踪奖励及动作变化惩罚。没有复现原始大规模训练的并行采样、课程和全部奖励。
- [六套微调记录](results/training.json)中，G1 的两种速度策略均复核了 1 轮加 2 轮续训，逐轮结果、末次评测和导出模型与连续 3 轮一致。[模型导出对照](results/export.json)检查每个新模型 8 个输入。微调前后有升有降，仍以官方模型为默认。[随机初始化实验](results/random.json)只用于验证从采样到参数更新的完整过程。G1 PPO 和 FastSAC 随机起步各训练 3 轮后仍在评测第 72 步和第 70 步跌倒。

## 人体动作重定向

```sh
mkdir -p runs
julia --project=. scripts/retarget.jl runs/fit
julia --project=. scripts/export_motion.jl runs/fit
```

[重定向](src/retarget.jl)从官方攀爬样例 `mocap_climb_seq_0` 读取 53 个标记点。按 1.32/1.78 缩放，髋部位置和方向给出根姿。选取左右髋、膝、踝、脚尖、肩、肘、腕共 14 个点，结合 MuJoCo 雅可比、肢段方向、关节限位和相邻帧正则做阻尼最小二乘拟合。[全 2,801 帧](results/retarget.json)中，保持同一根姿的默认关节姿态平均点误差为 0.2311 米，拟合后为 0.0898 米，零关节越限。用 MuJoCo Python 的刚体位姿独立复算。

`qpos.f64` 是每帧 36 个小端 Float64，根四元数为 wxyz。[Julia 导出器](src/export_motion.jl)沿用上游攀爬预处理每 4 帧取 1 帧，再按默认 30 Hz 解释。可用第二个位置参数指定取样后的帧率。关节做线性插值，根旋转做球面插值，用上游 51 刚体模型计算世界系位姿和速度，生成 50 Hz 的 `climb_g1.npz`。从首帧到末帧共 23.32 秒。拟合只约束运动学，未解算物体交互和地形接触。

## 用新动作训练 G1 全身跟踪

沿用上面的仿真环境变量和 `runs/fit`。从动捕重定向到导出新 ONNX 的步骤均可在 Julia 中离线运行。

```sh
clip=runs/fit/climb_g1.npz
julia --project=. scripts/infer.jl dance_ppo --motion "$clip"
julia --project=. -O1 scripts/train.jl dance_ppo runs/custom 10 --motion "$clip"
julia --project=. -O1 scripts/train.jl dance_ppo runs/more 2 runs/custom/trainer.jls --motion "$clip"
julia --project=. -O1 scripts/benchmark_motion.jl "$clip" runs/transfer
```

- `load_policy(:dance_fastsac; motion=path)` 和 `load_policy(:dance_ppo; motion=path)` 支持 [G1 全身跟踪 NPZ](src/motion.jl)。须使用小端、C 顺序、50 Hz、至少 2 帧的数组，包含 `fps`、`joint_names`、`body_names`、`joint_pos[T,36]`、`joint_vel[T,35]`、`body_pos_w[T,B,3]` 和 `body_quat_w[T,B,4]`。浮点数据可用 Float32 或 Float64，名称用 NumPy Unicode。按名称重排 29 个关节，提取 `torso_link` 的世界系位姿，四元数从 wxyz 转为 xyzw。额外物体的位姿不参与控制。
- `motion_sha256(p)` 对每帧 65 个 Float32 按时间顺序计算摘要。`p.sha256` 标识原始发布模型。`actor_sha256` 标识写入新权重和新动作后的 ONNX。续训要求动作与断点一致。仅加载自己生成的可信 Julia 断点。
- `rollout(s; start_frame=128)` 从默认站姿跟踪第 128 帧至片尾，帧号从 0 开始，跌倒即结束。指定 `--motion` 训练时，每轮采 128 步，沿参考时间轴向后推进。跌倒后从站姿接着下一帧训练，片尾回到第 0 帧。换段时清空动作历史，片尾按采样截断处理。

### 平地迁移实验

[双策略实验](results/custom_motion.json)使用相同的 1,167 帧攀爬参考。每套策略分别微调 10 轮，共采集 1,280 步。下表的连续回合只从第 0 帧开始一次。分段测试另取 10 个互不重叠的窗口，每段从站姿独立开始，前 9 段各 128 帧，末段 15 帧。

| 策略 | 首次跌倒，微调前 → 后 | 分段累计执行步数，前 → 后 | 完整通过的分段，前 → 后 |
|---|---:|---:|---:|
| PPO | 2.16 → 2.24 s | 675 → 697 | 2 → 2 |
| FastSAC | 4.60 → 3.84 s | 630 → 653 | 2 → 2 |

两套策略均未连续完成整段。平地场景没有动作所需的台阶和支撑物，参考脚底可能悬空或穿过地面。实验验证了动作迁移和训练流程，尚未得到可用的攀爬策略。画面左侧只显示拟合的参考姿态，右侧为 MuJoCo 实测回放，跌倒后定格。

![攀爬参考和四次平地回放](results/transfer.png)

两套策略各自先训练 5 轮再续训 5 轮，逐轮记录、最终评测及 ONNX 字节均与连续训练一致。[Python 独立复算](results/motion_export.json)对照所有关节及 51 个刚体的位姿和速度，最大绝对差小于 2×10⁻¹⁴。[ONNX Runtime](results/custom_motion_parity.json) 核对两份导出模型的每一帧、片尾截断及各 12 组动作探针，参考值全部相等，最大动作绝对误差 4.77×10⁻⁶。

## 三箱地形与接触校正

[攀爬样例](https://github.com/amazon-far/holosoma/tree/efd76761bf77f864c73b54a09486c882d87638d5/src/holosoma_retargeting/holosoma_retargeting/demo_data/climb/mocap_climb_seq_0)包含三个旋转箱体。用 `scripts/assets.jl` 准备资源并运行 `scripts/retarget.jl runs/fit` 后，在相同环境下执行以下命令。地形评测直接读取拟合的 `qpos.f64`，在 50 Hz 采样后再进行校正。

```sh
julia --project=. -O1 scripts/benchmark_terrain.jl runs/fit runs/terrain
clip=runs/terrain/corrected.npz
julia --project=. -O1 scripts/benchmark_motion.jl "$clip" runs/climb --terrain climb
```

- `runs/terrain` 同时输出 `raw.npz`、`corrected.npz`、各帧的姿态和间距 `reference.json`、八次连续回放的 JSONL 及汇总 `terrain.json`。两份 NPZ 可直接用于推理或训练。
- [地形](src/terrain.jl)从固定版本的三个 OBJ 顶点集求中心、半边长和偏航角，以 1.32/1.78 等比缩放后作为 MuJoCo 静态箱体。箱顶高 70.45、34.85、13.35 厘米。碰撞模型沿用 G1 控制用 MJCF。三箱用 `Simulator(p;terrain=:climb)`，对照用 `Simulator(p;spawn=climb_start())`。两者均从动捕第一帧的水平位置和髋部朝向开始，基座高 0.757 米、关节为默认站姿、初速为零。坐标原点在中间箱体内。
- [接触校正](src/clearance.jl)调用 `correct_contacts(s, qpos)`。针对 G1 的 29 个碰撞体和四个地形表面，用最近点法向与雅可比迭代修正关节和基座平移。保持根旋转和关节限位。对于距向上表面不足 2 厘米的脚，先尝试保持贴近，再优先消除穿透。三次平滑修正量并重新投影。用 MuJoCo 插值检查每对姿态间的三个 5 毫秒子步，遇到穿越棱边时将调整分摊到两端。
- 静态检查只涵盖机器人与地形，未解算自碰撞、动力学平衡或防滑。箱体随机器人缩放，形状和姿态取自上游，校正算法为本模块的实现。原始参考与校正参考都没有额外的支撑力。

![右小腿穿过箱体的第 407 帧与校正结果](results/terrain.png)

### 校正和仿真测量

[1,167 帧的几何检查](results/terrain.json)中，脚底穿透超过 1 毫米的帧数由 577 降为 0，其他碰撞体由 458 降为 0。原始最深穿透分别为 61.1 和 169.2 毫米。关节改动均方根为 0.0311 rad，基座位移最大为 12.25 厘米。双脚与地形最小间距都超过 2 厘米的帧数，原始为 194，仅做分离时为 282，加上脚底贴近约束后为 170。独立检查的 3,498 个帧间姿态也未发现穿透。未检查这些离散时刻之间的连续路径。局部关节修正速率最高达 12.28 rad/s，动作仍可能过快。

下表使用两套冻结的官方舞蹈策略。每格记录一次回合的首次跌倒时间，单位为秒。另列出在三箱场景用校正动作各微调 10 轮后的结果。

| 策略 | 平地原始 | 平地校正 | 三箱原始 | 三箱校正 | 三箱校正并微调 |
|---|---:|---:|---:|---:|---:|
| PPO | 2.16 | 2.40 | 2.24 | 2.40 | 2.36 |
| FastSAC | 4.60 | 5.12 | 4.96 | 3.64 | 2.14 |

[独立核验](results/terrain_audit.json)按同一状态用 ONNX Runtime 重建目标角，最大绝对差 6.61×10⁻⁶ rad。以记录的目标角重放 1,376 个控制步，各步状态与 Julia 一致。四次冻结策略的三箱回合中，FastSAC 的脚碰到箱体侧面，PPO 的脚未碰到箱体。四次均没有出现脚在箱顶承重。仅当接触法向朝上的分量至少为 0.99、脚从顶面受到的合计竖直力超过 1 N 才计为承重。另把 G1 直接放在每个箱顶站立作为对照，0.2 至 0.5 秒内平均载荷约 327.7 N，机身重量为 327.1 N。

[三箱训练](results/terrain_training.json)使用相同简化奖励和分段站姿重置。两个优化器都通过连续 10 轮与 5+5 轮续训对照，[导出的 ONNX](results/terrain_onnx.json) 参考帧与校正 NPZ 全部匹配。两套策略微调后都更早跌倒，仍未实现稳定攀爬。单独训练或续训时，把 `--terrain climb` 放在命令末尾，断点必须来自同一场地与同一参考。

```sh
julia --project=. -O1 scripts/train.jl dance_ppo runs/box 5 --motion "$clip" --terrain climb
julia --project=. -O1 scripts/train.jl dance_ppo runs/box2 5 runs/box/trainer.jls --motion "$clip" --terrain climb
python3 scripts/check_terrain.py runs/terrain > runs/audit.json
python3 scripts/check_motion.py "$clip" runs/climb
python3 scripts/terrain_report.py runs/terrain runs/terrain.html --audit runs/audit.json
MUJOCO_GL=egl python3 scripts/render_terrain.py runs/terrain runs/climb runs/terrain.mp4
```

交互报告可离线切换策略、场景和动作，联动显示基座轨迹和双脚间距。视频先按 2 倍速逐帧抽样显示运动学校正，再按原速播放两套策略在三箱场景微调前后的独立仿真。每次跌倒后停在终止姿态。

## 可选的对照与视频

独立复算使用 Python 3.12、NumPy 2.3.5、SciPy 1.17.0、onnxruntime 1.32.0、onnx 1.24.0 和 mujoco 3.3.7。视频另需 Pillow、FFmpeg、EGL 和 Noto Sans CJK。视频由导出的 qpos 逐帧渲染，25 fps，只有相机路径经过平滑。

```sh
python3 -m pip install numpy scipy onnxruntime onnx mujoco==3.3.7 pillow
python3 scripts/oracle.py > runs/fixed.json
python3 scripts/oracle.py runs/closed > runs/parity.json
python3 scripts/check_export.py runs/training > runs/export.json
python3 scripts/check_retarget.py runs/fit
python3 scripts/export_motion.py runs/fit --check
python3 scripts/check_motion.py runs/fit/climb_g1.npz runs/transfer
MUJOCO_GL=egl python3 scripts/render.py runs/closed runs/comparison.mp4
MUJOCO_GL=egl python3 scripts/render_motion.py runs/fit/climb_g1.npz runs/transfer runs/transfer.mp4
```

`export_motion.py` 不带 `--check` 时可单独生成 NPZ，已有文件不会覆盖。迁移视频将 50 Hz 仿真的每一步按 25 fps 播放，速度为原来的 0.5 倍。

模块不包含 Isaac Sim、MJWarp GPU 训练、FastSAC 分布式训练、完整的交互网格重定向、真机 SDK 桥或实机验证。仅供离线研究和仿真。上游版权和模型来源见 [NOTICE](NOTICE) 和 [LICENSE](LICENSE)。
