# MimicNow.jl

用 Julia 在 CPU 上运行 [MimicNow](https://github.com/wangyenjen/MimicNow/tree/5b88138e0ceebb16f29b692da0d216090c216c86) 的 29 自由度 Unitree G1 控制器。支持全部 10 组公开权重、14 部位跟踪评分、世界模型训练和课程重置。可选的 PyTorch 脚本用真实仿真记录微调策略，导出的权重可以在 Julia 中重新评测。

![左侧为 Holosoma 参考，右侧为 MimicNow 闭环，底部显示位置和终止指标](results/preview.png)

[论文](https://arxiv.org/abs/2612.39768) 的 15 分钟训练与全覆盖结果使用 RTX 5090、Isaac Lab Newton/MuJoCo-Warp 和获得授权的 BONES-SEED 子集。本目录报告的是 **MuJoCo 3.3.7 CPU 上的独立实验**。随附动作来自同一仓库的 [Holosoma.jl](../holosoma/README.md)。未使用 BONES-SEED，未验证论文的 129,514 段全覆盖结果。

## 跑第一个回合

以下命令以仓库根目录为起点，使用 Linux x86-64、Julia 1.12.6、Python 3.12。运行 Julia 评估只需要 MuJoCo 共享库。下面用 Python wheel 获取该库。输入输出目录分开，重复运行时请选择新的输出目录。

```bash
cd mimicnow
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. test/runtests.jl
julia --project=. scripts/assets.jl
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r scripts/requirements-cpu.txt
export MUJOCO_LIBRARY="$(python -c 'import mujoco,pathlib; print(next(pathlib.Path(mujoco.__file__).parent.glob("libmujoco.so.*")))')"
export MIMICNOW_ROOT="$PWD/assets"
export ACTOR="$MIMICNOW_ROOT/checkpoints/mimicnow_seed0.pt"
julia --project=. scripts/evaluate.jl runs/demo "$ACTOR" data/*.npy
```

[下载脚本](scripts/assets.jl) 从固定提交获取 40 个文件，检查 SHA-256。默认下载 seed 0，指定 `scripts/assets.jl 0 1 2 3 4 5 6 7 8 9` 可取全十组。已有该版本上游仓库时可跳过下载，直接将 `MIMICNOW_ROOT` 指向其根目录。Julia 先匹配官方文件摘要，再读取 ZIP 中的张量存储，不执行 pickle。自训练权重使用下文的 NPZ 转换路径。

每个输入产生一份 NPZ，另有 `evaluation.json` 汇总。视频从仿真状态逐帧渲染，左侧为参考，右侧为真实闭环输出。渲染另需 ffmpeg、Noto Sans CJK、DejaVu Sans Mono 和 EGL 或 OSMesa。

```bash
MUJOCO_GL=egl python scripts/render.py runs/demo/dance_ppo.npz runs/demo.mp4 --cover runs/preview.png --cover-time 2.8
```

### 实测与失败案例

下表均由 seed 0 的同一策略执行。PPO、FastSAC 指产生参考动作的 Holosoma 策略。每段从自己的首帧重置，输入的前 10 帧历史用首帧观测填充。四条完整平地记录共 14,744 个控制步，逐段等权平均归一化回报 **0.8963**，14 部位位置 RMSE **2.71 厘米**。

| 参考 | 完成步数 / 参考步数 | 归一化回报 | 身体 RMSE |
|---|---:|---:|---:|
| G1 行走 PPO | 699 / 699 | 0.9677 | 1.96 cm |
| G1 行走 FastSAC | 699 / 699 | 0.9644 | 2.01 cm |
| G1 舞蹈 PPO | 6,573 / 6,573 | 0.8319 | 3.36 cm |
| G1 舞蹈 FastSAC | 6,773 / 6,773 | 0.8210 | 3.51 cm |
| 攀爬重定向，在平地运行 | 152 / 1,166 | 0.1060 | 10.01 cm |

[完整回合](results/full.json)与[官方 PyTorch 逐帧复算](results/full_parity.json)包括最后一行。共 14,896 步，最大动作绝对差 7.63×10⁻⁶，最大单步奖励差 8.15×10⁻⁸，最大身体位置 RMSE 差 1.97×10⁻⁷ m。复算给原版 Policy、G1Kinematics 和 MDP 传入相同的状态与动作历史，检验的是策略和评分实现。两个物理后端的接触轨迹仍可能不同。

攀爬在平地运行时，第 152 步参考骨盆高 0.870 m，实际高 0.614 m。另用 [Holosoma 三箱地形](../holosoma/results/terrain.json) 测试，原始参考和接触校正后的参考分别在第 152、134 步因骨盆高度差超限终止。校正后的参考在平地完成 153 步。**四次都未完成攀爬**。详见[迁移记录](results/transfer.json)和[复算](results/transfer_parity.json)。

### 动作格式和全库入口

- `data/*.npy` 为 50 Hz 的 501 帧样例，首尾间隔 10 秒。行走取原记录第 1–501 帧，舞蹈取第 3301–3801 帧。先用相邻 Holosoma 包生成 `runs/closed/*.jsonl`，再运行 `julia --project=. scripts/samples.jl ../holosoma/runs/closed runs/samples` 即可重新切片。样例与完整回合有各自的起始状态和末尾目标窗，见[样例结果](results/demo.json)和[逐帧核验](results/demo_parity.json)。
- `load_motion` 也读 Holosoma 的 JSONL 和带 SDK 关节名的重定向 NPZ。JSONL 每行的 `x` 为 36 维 qpos 和 35 维 qvel。NPZ 要求 `fps=50`，`joint_pos` 有 36 列，`joint_vel` 有 35 列。MuJoCo 自由关节的局部角速度在读取时转到世界坐标系。
- 上游准备好的 `states.npy` 每行 76 维，依次为骨盆位置、按行展开的 3×3 旋转、世界线速度和角速度、29 个关节角与角速度。用 `MotionStore(dir)[id]` 按 1 起始的序号或名称读取单段。目录须有 `library.json` 和 C 顺序 float32 的 `states.npy`。数据授权与准备步骤见[上游工具说明](https://github.com/wangyenjen/MimicNow/blob/5b88138e0ceebb16f29b692da0d216090c216c86/tools/README.md)。

```bash
# 从已授权的动作库逐段读取，可省略最后两个参数以遍历整个库
julia --project=. scripts/evaluate_store.jl runs/subset "$ACTOR" "$STORE" 1 20

# 从完整 Holosoma 回放评测，并用自己的原始与接触校正 NPZ 复测迁移
julia --project=. scripts/evaluate.jl runs/full "$ACTOR" ../holosoma/runs/closed/{g1,dance}_{ppo,fastsac}.jsonl "$RAW"
julia --project=. scripts/transfer.jl runs/boxes ../holosoma/results/terrain.json "$RAW" "$CORRECTED"
```

### 实现和评分

1. [控制器](src/actor.jl) 每步读取 10×99 的观测历史和未来 10×73 的目标。目标在片段尾部钳到末帧。32 维运动编码与观测进入共享解码器，两路镜像输出还原后取均值，加上原版参考 PD 先验。10 组原始权重各对照 23 帧，见[核验数据](results/seeds.json)。
2. [模拟器](src/simulator.jl) 使用官方修订版 G1 MJCF，启用自碰撞，按电机设置反射惯量和 10 Hz、阻尼比 2 的位置驱动。50 Hz 策略每步保持四个 5 ms 的 implicitfast 子步。MJCF 保留关节力矩上限，未另行实现 Isaac Lab 的速度上限和训练时的域随机化。
3. [运动学](src/kinematics.jl) 比较 14 个身体部位的位置、旋转、线速度与角速度。参考身体在水平位置和航向上重新对齐，骨盆位姿仍用世界系误差。另扣动作变化和软限位代价。归一化回报除以整段可得的最大回报 `0.1 × (帧数 − 1)`，提前失败会失去剩余得分。
4. 骨盆高度差超过 0.25 m 或旋转矩阵元素 R₃₃ 的差超过 0.8 时终止。后者为无量纲差值。按官方评测定义，`peak_margin` 在行动前统计，失败片段至少为 1。NPZ 的 `margins` 和 `errors` 是动作执行后的逐步记录，包含失败的最后一步。提前终止时额外保存至多 9 帧 `lookahead` 以还原策略目标。
5. [自碰撞](src/clearance.jl) 用拟合的腿部和身体间距网络，首帧对腿间距小于 1 cm 的姿态做迭代修正。拟合间距有误差，不能保证几何上无穿透。可微自碰撞代价仅用于想象中的策略更新，未加入评测得分。

## 训练和课程

### Julia 世界模型与物理回访

```bash
julia --project=. scripts/curriculum.jl runs/course "$ACTOR" fit data/g1_ppo.npy data/dance_ppo.npy
```

[Julia 动力学](src/world.jl) 用 133 维航向不变状态、动作与上下文，回归 70 维局部增量修正。位置漂移的半隐式权重为 0.625。CPU 示例用两层 128 单元的 LayerNorm/SiLU 网络、一步残差损失、手写反向传播和 Adam。模型在筛查期间冻结，评分用最坏终止裕量加每四步采样的最大锚定位置 RMSE 除以 0.25 m。

[课程](src/curriculum.jl) 以一秒为一段，合并近期筛查结果、真实物理失败与镜像证据。用 Thompson 采样选择复习片段，混合反向二分起点和按动作簇平衡的基础起点。可恢复此前从首帧实际到达的状态与上一步动作，重新填充观测历史。回访产生新的物理转移后重新拟合世界模型。这个命令保持策略权重不变。

[实测](results/curriculum.json) 中，1,000 条转移上的归一化训练损失从 0.9768 降到 0.2748。小模型把两段都标成高风险，物理回放均通过，说明长时预测仍有误报。6 次回访包含一次携带状态重置和一次反向二分，共得到 2,865 条可用转移。见[回访的独立复算](results/curriculum_parity.json)。筛查分数不能代替物理通过率。

### 多步动力学、策略与价值网络微调

[CPU 微调脚本](scripts/finetune.py) 复用原版 PyTorch 模块和解析奖励，依赖固定版本的上游代码。直接使用 Julia 输出的一条连续仿真记录，可选课程中的 `episode*.npz`。默认以 8 步自回归窗口拟合世界模型，叠加身体位置损失。再通过 8 步想象展开训练完整策略和双价值网络。使用软终止、梯度裁剪、间距代价、λ 回报与 EMA。CPU 路径使用 Adam 和小批量，未实现大规模 GPU 采集、CUDA Graph、FP8 和全库时间调度。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
git clone https://github.com/wangyenjen/MimicNow.git runs/upstream
git -C runs/upstream checkout 5b88138e0ceebb16f29b692da0d216090c216c86
UP="$PWD/runs/upstream"
python scripts/finetune.py --upstream "$UP" --replay runs/demo/g1_ppo.npz \
    --checkpoint "$ACTOR" --output runs/ema.pt --world runs/world.npz --report runs/fit.json
python scripts/convert_actor.py runs/ema.pt runs/ema.npz --upstream "$UP"
julia --project=. scripts/evaluate.jl runs/updated runs/ema.npz data/*.npy
julia --project=. scripts/curriculum.jl runs/review runs/ema.npz runs/world.npz data/g1_ppo.npy data/dance_ppo.npy
```

[训练记录](results/finetune.json) 使用行走 PPO 的 500 条转移，40 次世界模型更新和 4 次策略与价值网络更新。固定训练窗口损失从 16.7759 降至 6.0448，想象回报从 0.74374 略降至 0.74368。[四段重新仿真](results/finetuned.json)与[微调后复算](results/finetuned_parity.json)显示，平均身体 RMSE 从 3.42 厘米降至 3.36 厘米，平均回报从 0.8558 升至 0.8613。舞蹈 FastSAC 的单段回报由 0.7487 降到 0.7451。样本少且含训练动作，不能据此断言泛化性能提升。保留原版 seed 0 为默认权重。

## 独立核验

```bash
python scripts/check_replay.py --upstream "$UP" runs/demo/*.npz --output runs/parity.json
python scripts/check_replay.py --upstream "$UP" --checkpoint runs/ema.pt runs/updated/*.npz
PYTHON="$(command -v python)" julia --project=. scripts/check_seeds.jl "$UP" runs/seeds.json
python scripts/convert_actor.py "$ACTOR" runs/seed0.npz --upstream "$UP"
MIMICNOW_ACTOR="$ACTOR" MIMICNOW_CLEARANCE="$MIMICNOW_ROOT/data/g1_description" \
MIMICNOW_ORACLE=runs/seed0.npz MIMICNOW_WORLD=runs/world.npz julia --project=. test/runtests.jl
MIMICNOW_ROOT="$UP" MIMICNOW_REPLAY=runs/demo/g1_ppo.npz python test/test_finetune.py -v
```

[上游代码](LICENSE)适用 Apache 2.0。G1 模型适用 [BSD 3-Clause](LICENSE-Unitree)。来源与修改见 [NOTICE](NOTICE)。
