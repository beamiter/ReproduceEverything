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

## Batch H：低精度位置编码与激活尾部

- `positional_embedding` / `relative_positional_embedding` 曾先把整数位置转换为输出类型 `T`：Float16 中 2049 舍入为 2048（相邻位置编码完全相同），超过 65504 溢出为 `Inf` 并报错；Float16 `L=3000` 最大误差 0.96，Float32 `L=4096, d=64` 为 2.1e-4。现于至少 Float64 中计算相位、最后只舍入一次（误差 ≤ 半 ulp）；`base` 仍在输出类型中校验。一次性建表开销约为原来的 2 倍（`1024×512` Float32：6.6 → 12.8 ms）。
- `swish`/`silu`/`gelu`/`mish` 在 `-Inf` 返回极限 `-0.0`（此前 `-Inf·0 = NaN`）；`relu(NaN)` 传播 NaN（此前返回 0，会掩盖上游 NaN）。sigmoid 不再计算正指数：Float16 `swish(-12)` 由 0 变为 −7.37e-5。GELU 改用恒等式 `(1 + tanh u)/2 = σ(2u)`，避免 `1 + tanh(u)` 抵消：Float32 `gelu(-5)` 相对误差 30% → 5e-7，`gelu(-6)` 由 0 变为 −8.44e-11。
