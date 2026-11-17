# G1 并联踝：Julia 与 Pluto

入口 `parallel_ankle.jl`，只用 Julia 标准库。用 Pluto 打开后拖动 pitch/roll 滑块。

```sh
julia --startup-file=no ankle/test/runtests.jl
julia --startup-file=no ankle/parallel_ankle.jl
```

- `src/ParallelAnkle.jl`：来自原模型坐标的杆长闭环、解析 IK、局部 FK、解析 Jacobian、速度/力矩/反射惯量。
- `parallel_ankle.jl`：中文技术分享、交互机构示意、工作空间、正确/错误初始化对照。
- `assets/g1_tendon_primitive.xml`：原 Apache-2.0 tendon 模型派生，去除全部 CAD 网格，添加不参与碰撞/质量计算的基本几何。
- `test/mujoco_check.py`：可选 MuJoCo 4.0.1 模型加载与有限步积分验证，不是实机验证或稳定性证明。

## 约定和限制

小腿局部坐标，SI 单位；`q=[pitch,roll]`，`u=[A,B]`；G 把足端速度映射到电机速度。
IK 先选合法电机范围内最接近 seed 的装配；连续轨迹应传入上一时刻 seed。FK 为局部数学求解，非全局唯一，也不自动检查电机范围或机械挡块。
默认名义杆长来自 XML 的 springlength，MuJoCo equality 使用 qpos0 处实际长度，两者有亚微米舍入差。
若需逐位匹配动力学参考态，须用 qpos0 长度重新构造 Geometry；不可混同。
测量挡块多边形不是完整碰撞或实机安全包络。

这是几何/传动实现和教学文档，不含原文全部动态交互场景，不宣称已完成机器人控制或硬件验收。

## 来源

Kevin Zakka / Qiayuan Liao, https://kzakka.com/closing-the-loop/ 。原模型
https://kzakka.com/closing-the-loop/assets/g1_ankle_models.zip 。模型与代码 Apache-2.0，见 assets/LICENSE 和 NOTICE。
无 CAD 网格再分发。原文文字/插图 CC BY 4.0；本 notebook 使用独立中文讲解与原创 SVG 示意。

## 本次验证（2026-11-17）

Julia 1.12.6 的 502 项测试通过；notebook 脚本完整执行通过；Pluto 1.1.0 实际响应式运行无错误，设置 pitch=-20°、roll=8° 的 bond 后 q 与依赖输出正确更新。SVG 已渲染检查，尚未做浏览器鼠标拖动验收。
MuJoCo 4.0.1 原始坐标对照最大误差 5.55e-17 m；派生模型 1000 步有限值烟雾测试通过，不能据此保证所有状态稳定。

可选 Pluto 回归：在装有 Pluto 的项目下运行 `julia ankle/test/pluto_reactive_check.jl [输出HTML路径]`。HTML 是静态快照，加载界面资源可能需要网络；交互重算需在 Pluto 中打开 `.jl`。
