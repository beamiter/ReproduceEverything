# G1 双向跨地块实测

三种策略从同一组四个起点分别前进和后退，每次以 0.8 米/秒持续发令 10 秒。前进时教师通过全部四组，两套学生各有跌倒。后退时两套学生均通过全部四组，教师有一次跌倒，另一次虽走满 10 秒但只测到一只脚在相邻地块承重。

| 策略 | 前进通过 | 前进跌倒种子 | 后退通过 | 后退跌倒种子 |
| --- | ---: | --- | ---: | --- |
| 教师 | [4/4](teachers-forward.json) | 无 | [2/4](teachers-backward.json) | 377 |
| Holosoma | [2/4](holosoma-forward.json) | 369、377 | [4/4](holosoma-backward.json) | 无 |
| Original | [3/4](original-forward.json) | 377 | [4/4](original-backward.json) | 无 |

同一组种子提供了两种不同的失效样本。

- [Original 前进](original-forward.json)的 377 号回合左脚越线承重 9 个采样点、右脚 1 个，骨盆最终到达 5.58 米，但第 383 步高度过低，未能完成 10 秒。
- [教师后退](teachers-backward.json)的 381 号回合走满 500 步，骨盆最终到达 −5.41 米。右脚在相邻地块测到 11 个承重采样点，左脚为 0，未满足双脚承重要求。

样本只覆盖四个起点，正反方向复用同一地形与初始状态。四个起点的 x 都为正，前进所需的越线距离更短，前方相邻地块的地形难度更高。结果适合定位具体失败回合，尚不足以给三种策略排名。

## 复现方法

使用 Linux x86-64、Julia 1.12.6、双精度 MuJoCo 3.3.7，Julia 和 BLAS 各用一个线程。按 [RPL.jl](../../../README.md) 准备资源，在 `rpl/` 目录执行。两条指令分别为 +0.8 和 −0.8 米/秒，各用 369、373、377、381 四个种子，中心地块难度 0.2。前进方向的相邻地块难度为 0.3，后退方向为 0.1。

```bash
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for model in teachers holosoma original; do
  julia -O0 --startup-file=no --project=. scripts/assess.jl --crossing  0.8 "$RPL_ROOT" "$model" 4 369 0.2 > "$model-forward.json"
  julia -O0 --startup-file=no --project=. scripts/assess.jl --crossing -0.8 "$RPL_ROOT" "$model" 4 369 0.2 > "$model-backward.json"
done
for direction in forward backward; do
  for student in holosoma original; do
    julia -O0 --startup-file=no --project=. scripts/assess.jl --compare "teachers-$direction.json" "$student-$direction.json"
  done
done
```

## 测量口径

- 每次独立创建 `:distill` 环境，以相同随机数流抽取动作与扰动。重置时保留随机抽样的消耗量，再把片段起始相位设为零，固定 500 个策略动作的速度与行走标志。起始课程的手臂动作缩放为零。各策略使用官方权重，学生使用完整分辨率双相机，教师使用高度扫描。配对比较核对同向、同种子、整张地形、动作片段和初始状态摘要。
- `state_sha256` 直接摘要 71 个 Float32 分量，保留正负零。与旧的随机相位实验相比，片段起点改变可能让上肢动作乘零后的符号位变化。跨地块报告只和同样从第 0 秒开始的跨地块报告配对。
- 首次跌倒即结束。训练中的超时判定优先于跌倒。这里对第 500 步物理状态单独检查倾斜与高度，仍超限时计为跌倒。`crossing.end_x` 取最后一个动作后、自动重置前的骨盆位置，`last_x` 保留原评测中的动作前位置。
- 中心地块延伸至约 ±4 米，接下来是 1 米过渡带。指定方向多留 0.2 米余量。前进时检查 x > 5.2 米，后退时检查 x < −5.2 米，均按地图坐标。`crossing.neighbor_samples` 依次为左、右脚的承重采样次数，在每个动作前检查踝中心越线、踝高超过 −0.1 米、向上净足力超过 30 N。两脚可以在不同时刻满足条件，连续承重可贡献多个采样点。
- 同时满足走满 500 步、未跌倒、结束时骨盆越线和两脚均有越线承重才记为通过。该指标衡量能否到达相邻地块，无法据此判断跨过的间隙个数或完整地图通过率。
