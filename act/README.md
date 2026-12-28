# BimanualACT.jl

[ACT · Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://tonyzhaozh.github.io/aloha/) 的双臂方块交接复现。两只 ViperX 机械臂在桌面上传递一个边长 4 厘米的方块。右臂负责抓取、抬起，左臂负责接手。

![同一初态的两套权重在 MuJoCo 中的交接近景](results/preview.png)

Julia 直接读取两套公开 Safetensors，执行视觉网络、Transformer、动作分段、时间集成、双臂控制和奖励判定。MuJoCo 原生库负责动力学与相机渲染，小型 C 接口处理结构体和 EGL 上下文。运行策略不需要 Python、PyTorch、ONNX 或模型格式转换。Python 脚本用于独立验证、导出浏览器网格和制作视频。

## 抓取前方块移动

同一套紧凑 ACT 权重在相同初态下分别运行两次。第 30 步后把方块沿桌面平移 3 厘米。仅看首帧有 **11/50** 次交接达标，末尾没有一次持续独持。第 31 步前增加一张顶视图并平滑更新动作后，**50/50** 次完成交接且保持独持。移动时间和幅度固定，位置、位移方向及干预参数均不直接输入策略。

[![两种控制方式的三维回放](results/recovery/preview.png)](RECOVERY.md)

在 `act/` 运行 `julia --project=. -e 'using Pkg; Pkg.instantiate()'` 和 `julia --project=. scripts/recovery_report.jl`，用浏览器打开 `runs/Recovery.html`。详见[扰动测试与复跑指南](RECOVERY.md)。

## 从零训练与交接结果

[训练指南](TRAINING.md)介绍两条可单独运行的 Julia 训练流程。紧凑模型使用解析示范和起始图像定位。原尺寸 ACT 直接处理图像和关节状态，已完成全网络梯度对照、30 次参数更新、独立权重导出和 12 个初态的闭环评测，详见[原尺寸实验](TRAINING.md#扩展至-30-个完整网络更新)。以下是 MuJoCo 3.3.7 上初态 1000–1099 的结果。

| 策略 | 输入与动作分段 | 首次达到 4 分 | 最后 10 步左手独持 |
| --- | --- | ---: | ---: |
| 从零训练的紧凑 ACT | 首帧 RGB 定位，一次规划 300 步 | 100/100 | 100/100 |
| LeRobot 公开权重 | RGB 与关节状态，每 100 步重规划 | 55/100 | 未测 |
| 原 ACT 公开权重 | RGB 与关节状态，每 100 步重规划 | 52/100 | 未测 |

紧凑模型和公开模型的训练数据、网络和观测方式不同。公开模型在达标时终止。紧凑模型执行到第 300 步，并额外检查右手完全松开后左手能否独立夹住方块。这个实验仅覆盖固定相机、已知颜色与大小的方块和标准重置分布。

[分阶段对照](TRAINING.md#逐个检查点对照)把 Adam 更新和残差读出层拟合分开。第 40 轮到第 120 轮，拟合前的验证动作误差下降，20 个新初态中的末段独持却从 19 次减少到 17 次。另可[逐分量比较原尺寸 ACT 的梯度](GRADIENTS.md)，用两套公开权重核对前向损失和反向传播。

[示范覆盖实验](DEMO_COVERAGE.md)在相同 16 个初态上对照 6 种网格和 3 种拟合方法。[原尺寸 ACT 的闭环对照](READOUTS.md)在同一次训练的第 30 和 90 次更新后各评测 5 种读出方式。只需 Julia 与项目依赖即可从仓库内的轨迹生成离线对照页。

[![从零训练与 LeRobot 策略在同一初态下的实测回放](results/handoff/preview.png)](TRAINING.md)

从 `act/` 目录生成交互报告。打开 `runs/Handoff.html` 即可对照 100 组轨迹、查看接触奖励和训练曲线。只生成报告无需仿真或公开权重。

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/handoff_report.jl
```

## 离线查看两套公开权重的 200 条轨迹

在 `act/` 目录使用 Julia 1.12.6 执行以下命令。仅生成回放不需要模型权重、MuJoCo 或显示器。

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/report.jl
```

打开 `runs/ACT.html`，拖动画面旋转视角，点击高度曲线跳到某一步，或点击「结果不同」切换到只有一套模型成功的初态。手机上两个视口上下排列。页面内嵌网格和逐步关节位姿，生成后可断网使用。浏览器不重新运行策略。支持 WebGL 的设备显示完整网格，否则显示连杆线框。

- 初态 1001 的两套策略都交接成功，LeRobot 用 232 步，原 ACT 用 247 步。
- 初态 1004 的 LeRobot 策略抬起方块后未达标，原 ACT 在第 275 步达标。
- 初态 1064 可用来定位 Julia 与 Python 的闭环差异，见下文。

## 加载公开权重并复跑

在 Linux x86_64 上验证。准备 C 编译器和支持无窗口 OpenGL 的 Mesa EGL，Debian 可安装 `build-essential libegl1 libegl-mesa0 libgl1-mesa-dri`。初始化依赖后，下载器会校验每个文件的 SHA-256，使用 MuJoCo 3.3.7 和 gym-aloha 0.1.5。模型权重合计约 394 MiB。仅使用从零训练的策略时可用 `scripts/setup.jl --physics-only` 跳过公开权重。

```sh
julia --project=. scripts/setup.jl
ACT_REQUIRE_FULL=1 julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. scripts/evaluate.jl 1 runs/single 1001
julia --project=. scripts/archive.jl runs/single
julia --project=. scripts/verify.jl runs/single
julia --project=. scripts/report.jl runs/single
```

测试在没有下载资源时覆盖随机采样、奖励、卷积、位置编码、时间集成、紧凑模型训练及其推理权重读写。`ACT_REQUIRE_FULL=1` 可防止漏测模型和仿真。完整测试需要默认物理版本。硬件和渲染器差异可能改变像素，模型精度测试使用预先保存的固定相机字节。

### Julia 接口

```julia
using BimanualACT, LinearAlgebra
BLAS.set_num_threads(1)
policy = load_policy(:lerobot)   # 也可以使用 :original
World() do env
    q = reset!(env, 1001)
    rgb = camera(env)           # 3 × 640 × 480，RGB UInt8，第一行在上
    chunk = plan(policy, rgb, q)
    @show size(chunk)           # 14 × 100
    for u in eachcol(chunk)
        step!(env, u) == 4 && break
    end
    @show state(env) contacts(env) pose(env)[17:19]

    # rollout 会从指定种子重新初始化
    r = rollout(env, policy, 1001)
    @show r.summary
end
```

`state` 返回左臂六个关节角与一个归一化夹爪开度，再加上右臂相同的七个量。`step!` 接收绝对位置目标，把每个夹爪开度转换为一对符号相反的滑动关节目标。每步包含十次 2 ms 积分，采用 dm_control 的 legacy_step 更新次序。顶视相机每 100 步采集一次图像，策略看不到方块真实位姿。轨迹中的方块位置仅用于验证和显示。

`rollout(env, policy, seed; horizon=25)` 每 25 步重新规划。`ensemble=0.01` 开启在线时间集成，每步都运行策略，按从旧到新的预测顺序使用指数权重。该模式计算量明显增加。表中两套模型都按发布配置每 100 步重规划，未启用集成。

### 批量复现与核对

```sh
LP_NUM_THREADS=1 julia --project=. -t2 scripts/evaluate.jl 100 runs 1000
julia --project=. scripts/archive.jl runs
julia --project=. scripts/verify.jl runs
julia --project=. scripts/report.jl runs
```

评测脚本依次接受回合数、输出目录、起始种子和可选模型名 `lerobot` 或 `original`。默认运行两套权重。CPU 上完整测量可能耗时数十分钟。脚本每个线程独立持有一个仿真环境，单线程 BLAS。

`scripts/archive.jl` 把两组模型的完整逐步记录写为 [trajectories.zip](results/trajectories.zip)。每条记录按小端 Float32 存放，每帧依次为 23 个位姿值、14 个实际执行的目标和 1 个整数奖励。首帧目标和奖励填零。以下命令直接检查仓库内的存档。验证脚本从种子生成初态，按原动作推进物理，逐帧核对 Float32 精度的位姿、奖励和终止时刻。

```sh
julia --project=. scripts/verify.jl
julia --project=. scripts/compare.jl
```

## 实测结果

[同初态对照](results/comparison.json)使用 1000–1099 共 100 个种子，每回合最多 300 步或 6 秒。Julia 与上游 Python 模型分别闭环，各自接收自己产生的图像和关节反馈。两组 Julia 轨迹合计 56,225 步，全部通过重放校验。

| 权重 | Julia 达标 | Python 达标 | 逐回合判定一致 | 上游历史记录的相同初态 |
|---|---:|---:|---:|---:|
| [LeRobot](results/lerobot.json) | 55 / 100 | [55 / 100](results/python/lerobot.json) | 98 / 100 | 81 / 100 |
| [原版 ACT](results/original.json) | 52 / 100 | [50 / 100](results/python/original.json) | 96 / 100 | 69 / 100 |

两套权重共 200 次独立对照，其中 194 次的达标判定一致。LeRobot 的差异初态为 1064 和 1079，原 ACT 为 1017、1047、1074 和 1094。

**成功标准**沿用 gym-aloha。指定左夹指接触方块，且方块未接触桌面时，奖励为 4 并立即结束。它允许右臂仍在接触方块，也没有要求左臂独立持物若干秒。判定来自指定几何体的接触对，无法据此推断真实机械臂的安全交接率。

| 回合最高奖励 | LeRobot | 原版 ACT |
|---|---:|---:|
| 0 · 未碰到指定夹指 | 4 | 2 |
| 1 · 右臂接触 | 10 | 19 |
| 2 · 右臂抬起 | 31 | 27 |
| 3 · 左臂接触，方块仍在桌上 | 0 | 0 |
| 4 · 左臂接触，方块离桌 | 55 | 52 |

[发布记录](results/published.json)来自两个模型版本的 `eval_info.json`。500 个历史回合的成功数分别为 415 和 341。当前两套实现均低于历史成绩。为检查物理版本的影响，固定同一组场景、控制器和 1000–1019 初态，另跑了 40 条 [MuJoCo 2.3.7 轨迹](results/legacy/trajectories.zip)。LeRobot 在 3.3.7 和 2.3.7 下分别为 7 和 6 次成功，原 ACT 分别为 8 和 9 次。换用旧物理库没有完全解释差距。此实验只替换了 MuJoCo，无法还原历史 GPU、图形驱动及完整软件栈。

```sh
julia --project=. scripts/setup.jl --legacy
ACT_MUJOCO=2.3.7 julia --project=. scripts/evaluate.jl 20 runs/legacy 1000
julia --project=. scripts/archive.jl runs/legacy
ACT_MUJOCO=2.3.7 julia --project=. scripts/verify.jl runs/legacy
```

### 同输入精度与闭环分歧

- 上游回归测试使用初态 1001 的两套权重、六个观测、8,400 个动作坐标。两次完整测试各通过 1,307 项。直接运行 `test/runtests.jl` 时，固定输入的动作最大绝对误差为 `8.64e-7` 左右。在干净目录重新下载资源并执行 `Pkg.test()` 时为 `1.07e-6` 左右。在本机用上游目标重放的 483 个控制步位姿与奖励一致，六张 RGB 图像逐像素一致。
- [初态 1064](results/divergence.json) 中，LeRobot 的 Julia 闭环在第 285 步达标，Python 到第 300 步最高奖励为 2。第二次规划前两边的相机图像相差 5 个像素，第 140 步首次出现奖励分歧，第 170 步方块中心距离首次超过 1 mm。第三次规划前已有 1,745 个像素不同，实际执行的动作坐标最大相差 0.1232。把 Julia 轨迹上的观测交给 PyTorch，三段动作最大绝对差降到 `5.97e-7` 以内。
- 训练路径包括 32 维变分后验、重参数化、填充掩码、L1 重建损失、KL 散度和动作输出层梯度。`objective(policy, rgb, q, actions; valid_steps=83, noise=ε)` 接收 14 × 100 的绝对目标和 32 维标准正态噪声样本。在关闭 dropout 的两组固定样本上，两次测试中损失与 PyTorch 的最大绝对差均小于 `1.2e-6`，输出权重梯度差均小于 `6e-8`。[完整训练流程](TRAINING.md)还支持全网络反向传播和 AdamW 更新。项目仅在仿真中验证。

## 来源与可选 Python 对照

- [原始 ACT 仓库](https://github.com/tonyzhaozh/act) · [LeRobot 模型定义](https://github.com/huggingface/lerobot/blob/3c0a209f9fac4d2a57617e686a7f2a2309144ba2/lerobot/common/policies/act/modeling_act.py) · [Gym ALOHA](https://github.com/huggingface/gym-aloha)
- [LeRobot 权重](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/tree/27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f)使用单独的归一化统计文件。[原 ACT 权重](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/tree/57b06c959f625b9098b4a70f3d937ea47d594568)由原仓库训练，经 LeRobot 发布方转换，内嵌归一化参数。两者均使用 ResNet-18、300 个图像 token、潜变量与关节状态 token、四层八头编码器和一层动作解码器。推理时潜变量取零。
- 参考脚本仅载入固定版本的 LeRobot 网络定义及必要依赖。保留上游 gym-aloha 的重置、动作映射、物理推进及奖励逻辑，仅在真正请求动作时渲染顶视图，省去未使用的相机画面。两套策略都在 CPU 上以 Float32 推理。许可见 [NOTICE](NOTICE)。

以下命令在单独的 Python 3.12 环境执行。视频另外需要 FFmpeg 和 Noto Sans CJK 字体。

```sh
julia --project=. scripts/setup.jl --reference
python -m pip install -r validation/requirements.txt
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless PYOPENGL_PLATFORM=egl
python validation/reference.py --count 100 --start 1000
python validation/training.py
# 下方命令使用前面生成的 Julia runs/ 轨迹
python validation/divergence.py
julia --project=. scripts/compare.jl runs
python validation/movie.py
```

`validation/scene.py` 从编译后的 MuJoCo 模型导出可视化网格。回放页面启动时用 MuJoCo 保存的测试姿态核对浏览器正向运动学。视频使用实际记录的位姿重新渲染，缩小了展示用阴影贴图，不参与策略推理。
