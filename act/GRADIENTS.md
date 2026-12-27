# 原尺寸 ACT 的逐分量梯度对照

同一个梯度矩阵交换两个非极值元素，范数和绝对值最大的分量都可能不变。[原有样本检查](test/full_gradient.jl)适合快速核对。[完整对照](validation/full_gradient.py)让 PyTorch 和 Julia 分别反向传播，再逐项相减。每组覆盖全部 153 个可训练张量，共 51,613,582 个 Float32 分量。冻结批归一化的缓冲区不在其中。

## 复现

从 `act/` 运行，使用 Julia 1.12.6 和独立的 Python 3.12 环境。安装步骤需要联网。两套公开权重和上游模型定义按固定版本下载，摘要见 [Julia 资产表](src/assets.jl)和[安装脚本](scripts/setup.jl)。CPU 版 PyTorch 也可从官方 CPU wheel 索引安装。建议为临时目录预留至少 650 MiB，另需模型、运行环境和内存空间。

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/setup.jl --reference
python -m pip install -r validation/requirements.txt
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ACT_REQUIRE_FULL=1 julia --startup-file=no -O1 --project=. test/runtests.jl
python validation/full_gradient.py --compare
```

最后一条命令从 PATH 调用 Julia。PyTorch 临时保存三个小端 Float32 文件，共约 591 MiB。Julia 按名称检查张量集合和形状，一次读入一个参考张量。命令退出时删除临时文件。输出 `runs/gradient_comparison.json` 列出每个张量的误差和判定，阈值未通过时命令返回非零。省略 `--compare` 仍只生成原先的 `runs/full_gradient.json`。

## 固定输入与判据

对每套策略，从对应的 [LeRobot](test/lerobot.zip) 或[原 ACT](test/original.zip) 记录中取首帧和第一段初始状态，用第二段 100 步动作作目标。PyTorch 种子为 42，两端使用同一份 32 维潜变量噪声。关闭 dropout，填充位置不参与动作重建，但分母固定为 100 × 14。单步用例关闭 KL 权重，仍单独核对 KL 数值。

[实测报告](results/handoff/gradient_comparison.json)使用 PyTorch 2.8.0+cpu 和 Julia 1.12.6。下表将全部梯度视作一个向量。整体相对 L2 是误差向量的二范数除以 PyTorch 梯度的二范数。

| 策略 | 有效步数 | KL 权重 | 总损失绝对差 | 整体相对 L2 | 最大分量绝对差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LeRobot | 83 | 10 | 1.252e-6 | 1.863e-5 | 1.988e-5 |
| LeRobot | 1 | 0 | 1.863e-9 | 5.971e-6 | 8.484e-8 |
| 原 ACT | 100 | 10 | 9.537e-7 | 7.933e-5 | 1.671e-4 |

[比较程序](validation/compare_gradient.jl)同时检查以下三项。

- L1、KL、总损失三项绝对差都不超过 `1e-4`。
- 每个张量的误差二范数不超过 `max(3e-5, 0.01 × 参考张量二范数)`。这允许接近零的张量使用绝对容差。
- 整体相对 L2 不超过 `1e-3`。每个分量都必须有限。

原 ACT 的最大分量差出现在 `decoder.layers.0.self_attn.in_proj_bias`。报告中的 `index` 从 1 开始，采用 Julia 列主序。卷积权重按输入通道、横坐标、纵坐标、输出通道排列。不同 CPU 内核的浮点结果可能有微小差异。这里的对照使用固定样本，不衡量交接成功率。

## 核对断点恢复

[短训练](TRAINING.md)可以在没有公开权重的情况下运行。下面用同一条示范和相同随机种子分别执行连续训练和断点恢复，需要已配置的 MuJoCo 3.3.7 与 EGL。

```sh
work=$(mktemp -d)
julia --startup-file=no -O1 --project=. scripts/train_full.jl "$work/direct" 2 1
julia --startup-file=no -O1 --project=. scripts/train_full.jl "$work/resumed" 1 1
julia --startup-file=no -O1 --project=. scripts/train_full.jl "$work/resumed" 2 1 --resume
cmp "$work/direct/full.json" "$work/resumed/full.json"
```

两轮共 6 次更新，连续和恢复训练的日志逐字节一致。分别加载本机生成的两个检查点，234 组模型数组、6 组归一化统计、AdamW 的一阶矩和二阶矩各 153 组和位置编码均逐位一致。随机数状态和优化器步数也一致。Julia 序列化文件本身的字节可以不同。只反序列化自己生成的检查点。

[AdamW](src/full_training.jl)在写入前检查参数集合、一阶矩与二阶矩的形状及数值，拒绝跨步骤漏传某个张量。[离线小测试](test/optimizer.jl)还覆盖梯度裁剪、两档学习率、负二阶矩和设置转为 Float32 后溢出的情况。
