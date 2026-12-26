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
python3 scripts/check_retarget.py runs/fit
python3 scripts/export_motion.py runs/fit
```

[重定向](src/retarget.jl)从官方攀爬样例 `mocap_climb_seq_0` 读取 53 个标记点。按 1.32/1.78 缩放，髋部位置和方向给出根姿。选取左右髋、膝、踝、脚尖、肩、肘、腕共 14 个点，结合 MuJoCo 雅可比、肢段方向、关节限位和相邻帧正则做阻尼最小二乘拟合。[全 2,801 帧](results/retarget.json)中，保持同一根姿的默认关节姿态平均点误差为 0.2311 米，拟合后为 0.0898 米，零关节越限。用 MuJoCo Python 的刚体位姿独立复算。

`qpos.f64` 是每帧 36 个小端 Float64，根四元数为 wxyz。导出时沿用上游攀爬预处理每 4 帧取 1 帧，再按默认 30 Hz 解释，可用 `--fps` 覆盖。关节线性插值，根旋转做球面插值，使用上游 51 刚体模型计算世界系位姿和速度。生成 50 Hz 的 `climb_g1.npz`。只拟合运动学目标，未解算物体交互、地形接触约束，也未训练攀爬策略。

## 可选的对照与视频

独立复算使用 Python 3.12、NumPy 2.3.5、SciPy 1.17.0、onnxruntime 1.32.0、onnx 1.24.0 和 mujoco 3.3.7。视频另需 Pillow、FFmpeg、EGL 和 Noto Sans CJK。视频由导出的 qpos 逐帧渲染，25 fps，只有相机路径经过平滑。

```sh
python3 -m pip install numpy scipy onnxruntime onnx mujoco==3.3.7 pillow
python3 scripts/oracle.py > runs/fixed.json
python3 scripts/oracle.py runs/closed > runs/parity.json
python3 scripts/check_export.py runs/training > runs/export.json
MUJOCO_GL=egl python3 scripts/render.py runs/closed runs/comparison.mp4
```

模块不包含 Isaac Sim、MJWarp GPU 训练、FastSAC 分布式训练、完整的交互网格重定向、真机 SDK 桥或实机验证。仅供离线研究和仿真。上游版权和模型来源见 [NOTICE](NOTICE) 和 [LICENSE](LICENSE)。
