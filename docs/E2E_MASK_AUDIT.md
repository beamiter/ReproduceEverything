# E2E 时序掩码与因果性审计

审计基线：`b46016173be526f78bd82dd192a9ea153fb056a3`。本次仅验证离线
Float32 CPU 模型内核；相机特征、视频 token 与驾驶例子均为 synthetic 输入，
不构成真实视觉驾驶、实车闭环或 Tesla 模型复现证据。

## 基线中实际存在的问题

`TrajectoryEncoder` 已把 key padding mask 传给 Flux 注意力，不能把它描述为完全
没有 mask。确定缺陷是：padding 先进入 Dense，NaN/Inf 可通过 V 和残差污染有效
输出；最后乘零也不能消除 NaN。所有轨迹位置均无效时，softmax 的全部 key
都被屏蔽，输出为 NaN。时序 BEV 路径则没有帧有效位接口，无法表达真正缺失的
历史，时间戳也没有拒绝未来、重复或乱序有效帧。

新增的 6 维相机真实参数梯度检查还暴露了 `_stack_time` 的既有问题：generator
直接 splat 给 `cat` 时，当前 Zygote 没有相应构造器 adjoint。已改为显式 `map`
后拼接，保持数值和布局不变，使逐帧相机主干能训练。

在未修改基线代码时运行最小重现，结果为：

```text
masked_nan_finite=false
masked_nan_invariant=false
all_masked_output=Float32[NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN]
temporal_frame_valid=MethodError
```

同一脚本应用修复后得到：

```text
masked_nan_finite=true
masked_nan_invariant=true
all_masked_output=Float32[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
temporal_frame_valid_supported=true
```

审计时读取了已安装 Flux 0.16.10 的 `src/layers/attention.jl` 和 NNlib 0.9.38
的 `src/attention.jl`。NNlib mask 的形状应可广播至
`[key_length, query_length, heads, batch]`，**true 表示可见**；不可见 logit
被替换为负无穷，然后沿 key 轴 softmax。零个可见 key 因而需要显式处理。

## 输入与失效合同

| 接口 | 合同 |
| --- | --- |
| `plan_features(...; frame_valid=nothing)` | `[T,B]` Bool 或精确 0/1，默认全有效。外层 `E2EPipeline` 透传同名关键字。 |
| `TemporalKVGenerator(...; frame_valid=nothing)` | BEV、pose、timestamp 只有有效帧必须有限；无效内容在投影前清零。 |
| `TemporalTransformer(kv; frame_valid=nothing)` | 当前即最后一帧，必须有效。只读当前及更早的有效历史。 |
| 有效时间戳 | 必须有限且按索引严格递增；只比较有效帧，无效 padded timestamp 可为 NaN/Inf。重复时间、未来/乱序有效历史显式报错。 |
| 全部历史帧缺失 | 对该样本开放当前帧作为 memory；其他样本仍只开放其历史。不会运行全部 key 不可见的 softmax。 |
| `TrajectoryEncoder(..., mask)` | `[1,N,B]` Bool/0-1。位置、速度、航向的 padding 在各自 Dense 前用 `ifelse` 清除。全缺轨迹返回明确的全零 embedding。 |
| 自定义 `MultiHeadCrossAttention(...; key_valid=nothing)` | `[1,N_key,B]`。无效源先清除；全缺 key 使用有限 sentinel，最终输出和权重均明确置零。 |
| 有效值含 NaN/Inf | 显式 `ArgumentError`；掩码形状错误抛 `DimensionMismatch`。 |

5 维相机输入仍保留原兼容行为：只编码当前帧，再沿时间复制。它不能作为有历史
视觉证据的演示。6 维相机与 4 维视频 token 路径逐帧处理，并在视觉投影前清除
缺失帧；内容权重也按样本与帧屏蔽。所有当前帧缺失都会拒绝，避免凭空构造观测。
轨迹编码器全零 embedding 代表未知历史；需要真实初始运动状态的推理入口仍应
由上层拒绝未知状态或要求显式 `state0`。

## 验证

回归入口（独立 module，便于与其他测试同进程加载）：

```sh
julia --startup-file=no --project=e2e e2e/e2e_mask_test.jl
```

测试覆盖掩码 NaN/Inf 污染不变性、全部缺失和混合批次、实际模型参数梯度有限、
无效输入梯度为零、有效时间乱序/重复/非有限值拒绝、相机/视频缺帧和教师强制
动作的标签因果性。教师强制路径本来已正确右移动作并使用因果 mask，本轮保留
实现，新增测试证明改变当前与未来标签不会改变当前及更早输出。

本机 Julia 1.12.6 / Flux 0.16.10 / NNlib 0.9.38 实测结果：**49/49 通过**，
退出码 0，测试集报告用时 2m13.9s（包含首次编译，不能解读为推理性能）。
其中包括逐帧相机 `plan_features` 对模型参数的实际反向传播。

本轮不宣称性能提升。GPU、混合精度和分布式训练未验证；实际数据的时钟同步、
感知遮挡、丢帧恢复质量和真实道路安全均超出这些单元回归的证明范围。
