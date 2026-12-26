# PlaygroundSim.jl

在 Julia 中运行 [Google DeepMind MuJoCo Playground 的 RSS 2025 sim2sim 示例](https://github.com/google-deepmind/mujoco_playground/tree/f295d3dd9d63c4f32fa79abc0a7e11e0da05c0a4/rss2025/mujoco_playground/experimental/sim2sim)。六个官方策略都能读取传感器、推理、更新电机目标并推进 MuJoCo。可直接传入速度指令或方块目标姿态。

![Julia 实测轨迹在 3.50 秒时的 MuJoCo 回放](results/preview.png)

复现范围是公开权重的部署和物理闭环。网络、观测构造、相位和控制逻辑用 Julia 编写，物理由原生 MuJoCo C 库执行。未复现 MJX 训练、域随机化、硬件手柄驱动或实机部署。Python 仅用于独立核对和可选渲染。

## 开始运行

以下命令在本目录执行。使用 Julia 1.12.6。仓库包含六个原始 ONNX，约 5 MB。完成 Julia 环境安装后，可以离线验证网络。

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pkg; Pkg.test()'
```

物理闭环支持 Linux x86_64。下载器按版本获取模型、地形、许可证和 MuJoCo 3.3.7 共享库，安装后占用约 153 MiB。共享库直接从官方 wheel 提取，无需安装 Python。下载器会跳过已通过 SHA-256 校验的文件。可以通过环境变量 `PLAYGROUND_ROOT` 指定整个资源目录。已包含模型的压缩包也可运行相同命令校验文件。

```sh
julia --project=. scripts/download.jl
PLAYGROUND_REQUIRE_PHYSICS=1 julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. scripts/evaluate.jl
julia --project=. scripts/report.jl
```

在浏览器中打开 `traces/PlaygroundSim.html`。可选择 21 个任务，拖动时间轴查看位置、航向或方块角误差。原始轨迹和本次测量的 `evaluation.json` 也在 `traces/`。两个脚本均接受一个可选的输出目录参数。对照列取自仓库里的 [Python 实测结果](results/upstream.json)。

## 控制接口

```julia
using PlaygroundSim, LinearAlgebra
BLAS.set_num_threads(1)

p = load_policy(:g1)
actions = predict(p, zeros(Float32, 103, 4))  # 29 × 4，每列独立推理

Simulator(:go1) do sim
    for i in 1:300
        command = 51 <= i <= 250 ? (0.4, 0.0, 0.0) : (0.0, 0.0, 0.0)
        sample = step!(sim, command)
        @assert length(sample.action) == 12
    end
    @show state(sim).qpos[1:3]
end

Simulator(:leap_reorient) do sim
    set_goal!(sim, [1, 0, 0, 1])  # wxyz，自动归一化，绕 Z 轴 +90°
    for _ in 1:120
        step!(sim)
    end
    @show state(sim).qpos[end-3:end]
    reset!(sim)
end
```

移动任务输入为机体坐标系的前进速度、横移速度和偏航角速度，单位为 m/s、m/s 和 rad/s。省略命令时输入全零。每次 `step!` 执行一个控制周期，返回控制器采样时的 `obs` 和未经缩放的 `action`。`state` 返回积分后的时间、广义位置、广义速度、控制量及目标四元数副本。`reset!` 恢复初始姿态、动作历史和步态相位。使用 do 块自动释放资源，手动创建时应调用 `close(sim)`。

| 策略 | 场景 | 观测 → 动作 | 物理步长 × 子步 | 动作比例 |
| --- | --- | ---: | ---: | ---: |
| `:go1` | Unitree Go1 起伏地形 | 48 → 12 | 4 ms × 5 | 0.5 |
| `:g1` | Unitree G1 平地 | 103 → 29 | 2 ms × 10 | 0.5 |
| `:bh` | Berkeley Humanoid 平地 | 52 → 12 | 2 ms × 10 | 0.5 |
| `:t1` | Booster T1 起伏地形 | 85 → 23 | 2 ms × 10 | 1.0 |
| `:apollo` | Apptronik Apollo 平地 | 112 → 32 | 5 ms × 4 | 0.5 |
| `:leap_reorient` | LEAP Hand 手中转方块 | 57 → 16 | 2 ms × 25 | 0.5，增量限幅 |

- 网络读取器只接受这六份已校验的图。按原始顺序执行归一化、三层 SiLU、输出层、拆分和 tanh。无需格式转换或 ONNX Runtime。
- 在每个控制周期的最后一个物理子步用 `mj_step1` 和 `mj_step2` 包围推理，复现原始回调的采样时序。旧目标在前面的子步继续生效。
- Go1 的命令位于观测末尾。四个人形策略输入步态相位，Apollo 的步频随速度变化。T1 保留上游通过 NumPy 视图将颈部速度清零的行为。Berkeley 的官方脚本请求超出范围的关键帧，按 MuJoCo 3.3.7 的实际行为回退到默认初态。
- LEAP 按名称索引手指关节，用当前姿态乘目标姿态的逆，取旋转矩阵的后两行。每一步在当前电机目标上累加动作，再按执行器范围裁剪。

## 结果和限制

[Julia 记录](results/evaluation.json)与[上游记录](results/upstream.json)使用相同模型、初态和指令。每个场景独立重置一次，未添加恢复控制或人为固定基座。测试是确定性样例，无法估算随机初态的成功率。

**短时对照**　每台机器人取四个连续控制周期，共 24 帧。用 Python 记录的相同观测输入两套网络，动作最大绝对误差为 `1.94e-6`。让 Julia 独立生成观测、控制和物理状态后，观测、动作、电机目标、qpos 的最大绝对误差依次为 `5.01e-6`、`1.88e-6`、`9.39e-7`、`1.27e-7`。完整测试共通过 519 项检查，其中网络 99 项、安装校验 186 项、物理闭环 234 项。

**移动任务**　每段先静置 1 秒，再执行 4 秒命令，最后 1 秒输入归零。三组命令为直行 (0.4, 0, 0)、转弯 (0.3, 0, 0.35) 和侧移 (0, 0.2, 0)。每个控制周期采样一次。以基座高度大于初始一半且倾角小于 60° 作为本实验的直立判据。两套实现均有 15/15 段保持直立。

| 机器人 | 直行段 Δx (m) | 直行段 Δy (m) | 归零后 1 秒净位移 (m) | 转弯段转角 (rad) | 侧移段 Δy (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Go1 | 1.435 | 0.074 | 0.005 | 1.297 | 0.027 |
| G1 | 2.056 | −0.068 | 0.321 | 0.808 | 0.357 |
| Berkeley | 1.339 | 0.161 | 0.078 | 1.402 | 0.509 |
| T1 | 1.399 | 0.052 | 0.089 | 1.389 | 0.541 |
| Apollo | 1.212 | 0.037 | 0.138 | 1.463 | 0.599 |

表中位移采用世界坐标。理想直行距离为 1.6 m、转角为 1.4 rad、侧移距离为 0.8 m。Go1 侧移不足，G1 在直行归零后仍移动 0.321 m，两者在上游复跑中也出现。15 段中，Julia 与上游的 Δx、Δy、转角和停步位移最大绝对差分别为 0.043 m、0.022 m、0.042 rad 和 0.029 m。

**灵巧手**　从同一初态分别设置 X、Y、Z 轴的 ±90° 绝对目标，保持 6 秒。采用上游 [reorient.py](https://github.com/google-deepmind/mujoco_playground/blob/f295d3dd9d63c4f32fa79abc0a7e11e0da05c0a4/rss2025/mujoco_playground/_src/manipulation/leap_hand/reorient.py) 的角误差阈值 0.1 rad 和掉落高度 −0.05 m。两边均无掉落，只有 Z 轴两个目标曾达标，最后一帧均未达标。Julia 在 Z 轴正负方向首次达标分别用时 4.25 秒和 4.65 秒。独立闭环会随时间分化，Y 轴 +90° 的终态误差为 Julia 1.323 rad、上游 0.963 rad。相同的达标判断不代表轨迹逐帧一致。

## 可选的独立复核与渲染

[验证脚本](validation/reference.py) 提取经过校验的上游控制器类和加载函数，替换资源查找及手柄输入，保留官方回调。使用 Python 3.12、NumPy 1.26.4、MuJoCo 3.3.7、ONNX Runtime 1.32.0。省略最后一个输出路径可只生成四帧参考值。

```sh
python validation/reference.py assets traces/reference.json traces/upstream.json
cmp test/reference.json traces/reference.json
MUJOCO_GL=egl python validation/render.py --light --output traces
```

渲染器只读取 Julia 记录的 qpos，通过 MuJoCo 正向运动学绘制画面。需要 Pillow、FFmpeg、DejaVu 字体和可用的 OpenGL 后端。`--light` 在临时目录用 trimesh 和 fast-simplification 简化显示用的 STL，加快软件渲染，不影响测量。省略该参数使用原网格，添加 `--still` 只生成预览图。

[资产索引](assets.tsv) 依次记录安装后的 SHA-256、本地路径和上游相对路径。[下载脚本](scripts/download.jl) 固定 Playground 和 Menagerie 提交，调整了三个模型的相对网格路径以支持直接从磁盘加载。共享库在加载前校验哈希与 ABI 版本，[字段检查工具](validation/offsets.c) 可配合 3.3.7 头文件复核。许可和来源见 [NOTICE](NOTICE)。
