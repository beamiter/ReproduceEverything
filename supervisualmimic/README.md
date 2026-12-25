# SuperVisualMimic.jl

用 Julia 复现 [SuperVisualMimic](https://supervisualmimic.github.io/) 的 G1 视觉跑酷策略、MuJoCo 闭环和基于世界模型的联合训练。下面这帧取自本地仿真。右上角显示策略在这一步收到的延迟深度图。

![Unitree G1 撑越 76 厘米高的箱子，右上角为延迟深度图](results/dash.png)

部署使用[官网公开的 seed-2 视觉权重](https://github.com/SuperVisualMimic/supervisualmimic.github.io/tree/6097b0c1c79d595d81f4466935e57253b1bb2411/web_demo)，训练按[官方源码](https://github.com/SuperVisualMimic/SuperVisualMimic/tree/cf889b3f23abd894812b4dd0877268d08aa7a052)的 `ours` 实现。两条路径独立。公开 ONNX 只含部署所需的视觉网络、历史归一化和解码器。训练从随机参数开始。本文的跑酷成绩来自公开权重。

## 运行官方策略

在完整仓库中执行以下命令。使用 Julia 1.12，实测 1.12.6。物理仿真限定 Linux x86-64，直接调用 MuJoCo 3.16.0。神经网络前向、反向、相机与控制器用 Julia 运行，运行时不需要 Python、ONNX Runtime 或 CUDA。

```bash
cd supervisualmimic
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/download.jl
julia --project=. scripts/verify.jl
julia --project=. scripts/evaluate.jl
```

最后一条命令跑单条低台阶路线并写入 `runs/results.json`。下载器固定官网版本，校验压缩文件及解包结果的 SHA-256。它从官方 wheel 中只提取 MuJoCo 动态库与许可。默认资源路径为 `assets/`，可设置 `SVM_ROOT`。本地镜像 `SVM_ASSET_MIRROR` 可放原始 gzip、JSON、名为 `mujoco.whl` 的安装包及两个数据归档。

```bash
# 参数依次为路线、控制模式、输出路径、相机延迟种子
julia --project=. scripts/evaluate.jl course__269_lowroll90-highclimb-lowclimb58 commander runs/roll.json 1
julia -t 2 --project=. scripts/evaluate.jl singles commander runs/singles.json 1
julia -t 2 --project=. scripts/evaluate.jl courses commander runs/courses.json 1
julia -t 2 --project=. scripts/evaluate.jl obstacles clock runs/clock.json 1

# 导出两条实际闭环回放。需要 libcairo.so.2 和支持 libx264 的 FFmpeg
julia --project=. scripts/film.jl runs/vault.mp4 1.0
julia --project=. scripts/film.jl runs/recovery.mp4 0.5
julia --project=. scripts/report.jl results runs/report.html runs/vault.mp4 runs/recovery.mp4
```

- `singles` 和 `courses` 分别选一个障碍及多个障碍，`obstacles` 选全部 185 条障碍路线，`all` 另含 111 条无障碍路线。
- `commander` 根据位置、航向和路径进度发指令。第 269 号路线沿用网页的专用翻滚提示和回正逻辑。它会在指定位置发出向后指令。路线由外部控制器引导，策略根据深度图决定关节动作。
- `clock` 按参考时间发出录制指令。两者只用初始位姿和速度重置模型，之后每一步都由仿真得到当前状态。
- 评测采用官网演示的干净相机、机器人胶囊遮挡、60 或 80 ms 随机延迟及保留地形变体 8。每条路线独立重置延迟种子。此处种子 1 控制延迟，与权重的训练种子无关。

### 推理接口

```julia
using SuperVisualMimic
tables = load_tables()
p = Player()
try
    clip = first(tables.courses)
    reset!(p, clip; seed=1)
    action = step!(p, 6)  # 0 起算的 run forward
    @show length(action) sim_state(p.sim).qpos[1:3]
    @show play!(p, tables, clip; mode=:commander)
finally
    close(p)
end
```

单独推理用 `policy_action(policy, history, depth, command)`。历史是 93×10 的矩阵，最新帧在最后一列。每帧依次包含投影重力、陀螺仪、29 个相对关节角、29 个关节速度和 29 个上次动作。深度图为宽 87、高 58 的逐行向量，沿光轴测距并将 0.3–3 米缩放到 [−0.5, 0.5]。相机装在躯干，向下俯视 27°。方向输入是 15 维独热指令。三层卷积得到 128 维投影特征，编码成 32 维有界隐变量，与历史一起解码为 29 个动作。通过元数据中的偏置、缩放和执行器索引转换为目标角度，每个控制周期运行 4 个 5 ms 物理步。

## 训练

```bash
julia --project=. scripts/download.jl php5 parkour16
julia -O0 --project=. scripts/audit_clips.jl
# 参数依次为数据集、轮数、输出目录、偶数批量、想象步数
julia -O0 --project=. scripts/train.jl php5 30 runs/php5 2 32
SVM_LOCAL_POLICY=runs/php5/vision.jls julia --project=. scripts/evaluate.jl low_step__forward_walk0.8s_step0s commander runs/php5-low-step.json
julia -O0 --project=. scripts/train.jl parkour16 3 runs/parkour16 2 32
```

数据源和校验值来自[上游数据清单](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/cf889b3f23abd894812b4dd0877268d08aa7a052/src/supervisualmimic/assets.toml)。训练脚本只采样 `train/` 和变体 0–7。NPZ 原始轨迹用于训练，官网路线用于演示。可用 `load_clip(path,p.sim.meta; variant=9)` 直接加载另一个保留变体，然后交给 `play!`。

1. 按参考动作回报分布抽取起点，一半样本跟踪未来 10 帧目标，间隔 5 个控制步，另一半用视觉和方向。两个编码器共享一个解码器。真实 MuJoCo 轨迹用于更新归一化和回放缓冲。
2. 世界模型读取广义坐标状态、关节目标、48 个碰撞探针的间距与法向，共 192 个地形特征。用 8 个状态内的 7 次转移拟合速度变化，提前结束的片段只用有效前缀。四元数、状态积分和 14 个刚体的运动学复用[仓库内的 Julia 实现](../motion/src/supermimic/gencoord.jl)。
3. 展开可微世界模型。每一步从预测位姿更新探针及延迟图像。梯度经过状态、运动学与探针，在深度图处停止。用带生存概率的折扣收益、末端价值和隐变量模仿损失更新策略。模仿目标取自同一视觉样本的运动编码器，梯度只更新视觉分支。价值函数用 GAE 更新，折扣 0.99，λ 为 0.95。
4. MLP 内部线性层权重使用 Muon，其余参数使用 Adam。整体梯度范数上限为 1，策略另按元素裁到 ±0.1。CPU 的 Newton–Schulz 迭代使用 Float32。

训练输出每轮指标 `metrics.jsonl` 和纯视觉策略 `vision.jls`。只反序列化本地可信文件。首次反向传播会花数分钟编译。

```julia
using Serialization, SuperVisualMimic
p = Player(; policy=deserialize("runs/php5/vision.jls"))
try
    tables = load_tables()
    @show play!(p, tables, first(tables.courses); mode=:clock)
finally
    close(p)
end
```

默认采用较窄的 CPU 网络和小批量，按片段顺序采集。设置 `SVM_WIDTH=full` 可采用上游策略宽度 2048/1024/512/256、视觉特征 128、世界模型 2048/2048/2048、价值网络 256/128 及每轮 10 次世界模型更新。两种配置均使用固定 MJB 物理参数与相机安装位姿，训练加入本体感知噪声和图像扰动。未实现 4,096 个 GPU 并行环境、完整物理域随机化、硬件控制或全部基线，也未进行论文的 90,000 轮 Parkour16 训练。

## 测试和证据

```bash
julia -O0 --project=. test/runtests.jl
# 下载 php5 后启用一次真实采集和完整 32 步反向传播
SVM_TRAIN_TEST=1 julia -O0 --project=. test/runtests.jl
```

无外部资源时运行几何、噪声、策略、梯度、采样、优化器和合成 NPZ 测试。找到模型后，额外检验真实 G1 骨架、可微探针、五组官方样例、指令与闭环。详见[结果与统计定义](results/README.md)。保留上游 [Apache 2.0](LICENSE)、[NOTICE](NOTICE) 和 [Unitree 许可](LICENSE-Unitree)。
