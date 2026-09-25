# Sinusoidal time embedding：从 Pluto demo 抽出可测内核

## 结论

根目录 `time_embedding_demo.jl` 是 Pluto notebook：真正的实现约 70 行
（sin/cos 时间编码 + Swish/ReLU 对比），其余 ~1150 行是内嵌 Manifest，且
`include` 即 `@show` 并画图。`emb_dim = 2` 时原式 `log(base)/(half_dim-1)`
除零。

现结构：

```
embedding/
  embedding_final.jl        # module JuliaFunEmbedding
  embedding_final_test.jl
  Project.toml
  OPTIMIZATION_REPORT.md
```

根目录曾经的 `time_embedding_demo.jl` shim 已删除。

## 问题与处理

| 范围 | 原状 | 现状 |
| --- | --- | --- |
| **副作用** | include 即 `@show` + Plots | 纯函数；绘图留给调用方 |
| **`emb_dim=2`** | `half_dim-1 = 0` 除零 | `half_dim==1` 时频率为 `[1]` |
| **奇数维** | 静默截断 | 要求偶数 `emb_dim` |
| **输入** | 假定 `(1,N)` 矩阵 | 接受向量或 `(1,N)`；校验有限值 |
| **相对位置** | 无 | Round 44：`relative_positional_embedding` |
| **激活** | Swish/ReLU 对比 | Round 56：补 `gelu`（tanh 近似，无 NNlib）；Round 66：`mish` + `silu`（=`swish`）；Round 78：`softplus` / `leaky_relu`；Round 95：`elu`；Round 104：`softsign`；Round 109：`hardtanh` |

## 使用

```bash
julia --project=embedding embedding/embedding_final_test.jl
```

```julia
include("embedding/embedding_final.jl")
using .JuliaFunEmbedding
emb = sinusoidal_time_embedding(Float32.(0:0.1:1), 32)
```
