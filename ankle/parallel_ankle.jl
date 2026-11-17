### A Pluto.jl notebook ###
# v0.20.0
using Markdown
using InteractiveUtils

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000001
md"""
# 从串联关节到闭环传动：G1 并联踝的 Julia 实现

**可运行技术分享 · 左踝 · 米 / 弧度 · 原生 Julia 数值核心**

参考 Kevin Zakka 与 Qiayuan Liao 的 [Closing the loop](https://kzakka.com/closing-the-loop/)。
不是把两个电机直接叫作 pitch/roll：两个偏置曲柄经定长推杆共同约束足端，传动比随姿态变化。
本 notebook 复现该机构的几何和传动关系，并用交互示意、工作空间和数值验证解释它。

**范围**：这是闭环运动学与静力/等效惯量映射，不是 MuJoCo 动力学求解器；
不会显示未经仿真的“杆力”或稳定性曲线。真实 CAD 网格没有再分发。
"""

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000002
begin
    include(joinpath(@__DIR__, "src", "ParallelAnkle.jl"))
    using .ParallelAnkle
    using LinearAlgebra
    g = g1_geometry()
end

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000003
begin
    # A dependency-free Pluto bond. Base.get also supplies a default for script execution.
    struct AnkleSlider
        lo::Float64
        hi::Float64
        step::Float64
        default::Float64
    end
    Base.get(s::AnkleSlider) = s.default
    Base.show(io::IO, ::MIME"text/html", s::AnkleSlider) = print(io,
        "<input type='range' min='$(s.lo)' max='$(s.hi)' step='$(s.step)' value='$(s.default)' aria-label='ankle angle in degrees'>")
    macro bind(def, element)
        quote
            local el = $(esc(element))
            global $(esc(def)) = Base.get(el)
            el
        end
    end
end

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000004
md"""
## 1. 几何坐标与可交互装配

参考系固定在小腿，`q = [pitch, roll]`；足端先绕 y 轴 pitch，再绕偏置的 x 轴 roll。
`u = [A, B]` 是曲柄电机角，不是足端角。上游四元数被归一化成等效 y 轴转角。

推杆 A 长 **157.140 mm**，B 长 **221.671 mm**。足端两个连接点 y 坐标分别为 ±15 mm。
几何坐标来自上游 `tendon_motors.xml`；默认使用其中名义杆长，四舍五入会造成零位的微小装配误差，
因此“所有关节写零”不等于数学上严格闭环。

Pitch（度）
"""

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000005
@bind pitch_deg AnkleSlider(-40.0, 25.0, 1.0, 0.0)

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000006
md"Roll（度）"

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000007
@bind roll_deg AnkleSlider(-15.0, 15.0, 1.0, 0.0)

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000008
begin
    q = deg2rad.([pitch_deg, roll_deg])
    solution = try
        (motors=inverse_kinematics(g, q), error=nothing)
    catch e
        e isa DomainError || rethrow()
        (motors=nothing, error=sprint(showerror,e))
    end
end

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000009
solution.error === nothing ? HTML(svg_view(g,q;motors=solution.motors)) : md"无可用装配：$(solution.error)"

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000010
solution.error === nothing ? (
    foot_degrees=[pitch_deg,roll_deg],
    motor_degrees=rad2deg.(solution.motors),
    rod_error_metres=residual(g,q,solution.motors),
    inside_measured_stop_polygon=mechanical_limits(q),
) : nothing

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000011
md"""
## 2. 从定长约束得到解析逆解

令足端锚点为 ``p_i(q)``，电机曲柄端为 ``c_i(u_i)``，则

```math
f_i(q,u_i)=\frac12\left(\|c_i(u_i)-p_i(q)\|^2-L_i^2\right)=0.
```

转换到电机零位坐标系后，未知角只出现在正弦和余弦中：

```math
a_i\cos u_i+b_i\sin u_i=c_i^*,\qquad
u_i=\operatorname{atan2}(b_i,a_i)\pm\arccos\frac{c_i^*}{\sqrt{a_i^2+b_i^2}}.
```

实现保留两种装配解，先检查是否可达及电机范围，再选择距离 seed 最近的分支。
`seed` 对轨迹连续性很重要；不能对每帧各自挑随机根。超出可达域会显式报错，
不能靠夹紧 acos 输入把明显不可达姿态伪装成成功。

正解使用带回溯的局部 Newton：给定电机角求足端角。它依赖初始分支，不保证全局唯一。
"""

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000012
begin
    sample_q = deg2rad.([-20.0,8.0])
    sample_u = inverse_kinematics(g,sample_q)
    recovered_q = forward_kinematics(g,sample_u;seed=sample_q+[0.02,-0.01])
    (target=sample_q, recovered=recovered_q, error=norm(recovered_q-sample_q))
end

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000013
md"""
## 3. 速度、力矩与反射惯量

微分闭环约束得到 ``F_q\dot q+F_u\dot u=0``。因此

```math
G=\frac{\partial u}{\partial q}=-F_u^{-1}F_q,\qquad
\dot u=G\dot q,\quad \tau_q=G^\top\tau_u,\quad M_\mathrm{ref}=G^\top I_uG.
```

这里 `G` 的方向是**足端速度 → 电机速度**。力矩必须用转置，不能照抄速度变换。
下方矩阵会随滑块变化：pitch/roll 并没有两个互不干涉的恒定减速比。
上游电机反射 armature 为 0.00360972 kg·m²；这项不包含足、推杆和小腿的全部惯量。
接近曲柄奇异位形时本实现拒绝求解，不输出巨大但貌似精确的控制命令。
"""

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000014
solution.error === nothing ? (
    G=transmission(g,q,solution.motors),
    motor_speed=motor_velocity(g,q,[0.4,-0.2]),
    ankle_torque=ankle_torque(g,q,[5.0,-5.0]),
    reflected_inertia=reflected_inertia(g,q),
) : nothing

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000015
md"""
## 4. 工作空间不是一个矩形

“数学闭环可达”“电机限位允许”“测量得到的机械挡块范围”是三件事。
下图青色为三者均通过，橙色为闭环可达但越过拟合挡块，灰色为此 seed 分支下没有合法电机角。
挡块约束来自原文的四个 fixed tendon 加 roll 限位。它不是完整碰撞检测，也不是实机安全认证。
"""

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000016
begin
    workspace_svg = let io=IOBuffer()
        print(io,"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 720 320'><rect width='100%' height='100%' fill='#111827'/>")
        for p in -55:2:35, r in -20:2:20
            qs=deg2rad.([p,r])
            reachable=try inverse_kinematics(g,qs); true catch e; e isa DomainError || rethrow(); false end
            color=reachable ? (mechanical_limits(qs) ? "#34d399" : "#fb923c") : "#475569"
            print(io,"<circle cx='$(50+7*(p+55))' cy='$(260-5*(r+20))' r='3' fill='$color'/>")
        end
        print(io,"<text x='240' y='300' fill='white'>Pitch −55° … 35° (horizontal); Roll −20° … 20°</text></svg>")
        String(take!(io))
    end
    HTML(workspace_svg)
end

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000017
md"""
## 5. 一致初始化与 MuJoCo 模型的边界

只给 pitch/roll 写入动作捕捉帧，却把电机保留在旧角度，会违反杆长约束。
软约束求解器会产生纠正力，可能让足端偏离重置目标。正确次序是：
1. 指定足端 `q`，通过逆解得到相同装配分支的 `u`；
2. 若重置速度，使用 `u̇ = G q̇`；
3. 检查闭环残差后才开始积分。

原文比较 serial、massless tendon 和 explicit rod-body 三种动力学模型。
本核心对应 massless rod 的几何关系，不包括软约束积分、接触或杆惯性。
仓库 `assets/g1_tendon_primitive.xml` 提供不含 CAD 网格的上游 tendon 模型派生物，
用基本几何显示，供 MuJoCo 独立实验；Pluto 数值部分不依赖 MuJoCo。

**特别注意**：MuJoCo tendon equality 的目标长度来自参考 `qpos0`，不是 `springlength`。
本 Julia 核心默认用 XML 名义杆长；若逐位对齐 MuJoCo，应使用其参考态实测长度重新构造 Geometry。
两者不能未经对照就宣称动力学完全一致。原文的新 `discrete` integrator 等选项也可能要求较新的 MuJoCo。
"""

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000018
begin
    reset_q=deg2rad.([-25.0,10.0]); reset_u=inverse_kinematics(g,reset_q)
    (inconsistent_metres=residual(g,reset_q,[0.0,0.0]),
     consistent_metres=residual(g,reset_q,reset_u),
     motor_rates=motor_velocity(g,reset_q,[0.2,0.1]))
end

# ╔═╡ 248ac6a0-d3a1-4a12-90e2-b31a70000019
md"""
## 6. 可复现验收与下一步

在仓库根目录运行：
```sh
julia --startup-file=no ankle/test/runtests.jl
julia --startup-file=no ankle/parallel_ankle.jl
```

测试覆盖 99 个足端姿态的闭环残差、正逆解往返、解析 Jacobian 与中心差分对照、
虚功一致性与反射惯量半正定性，以及输入和未闭环状态拒绝。SVG 是投影示意，不冒充 CAD 或动态仿真。

下一步可把同一几何接入 retarget/WBC：先做位置和速度一致初始化，再加入逐电机速度/力矩约束。
不要仅把足端输出夹到矩形限位，或将姿态相关反射惯量当成常数。

### 来源与许可
- Kevin Zakka, Qiayuan Liao, [Closing the loop](https://kzakka.com/closing-the-loop/)
- [原始模型包](https://kzakka.com/closing-the-loop/assets/g1_ankle_models.zip)，代码/MJCF 为 Apache-2.0；见 `assets/LICENSE`、`assets/NOTICE`。
- 原文文字/图为 CC BY 4.0；这里是独立中文讲解与原创示意，不再分发 CAD 网格。
- Unitree G1 是其商标，本项目非官方工程验证。
"""

# ╔═╡ Cell order:
# ╟─248ac6a0-d3a1-4a12-90e2-b31a70000001
# ╠═248ac6a0-d3a1-4a12-90e2-b31a70000002
# ╠═248ac6a0-d3a1-4a12-90e2-b31a70000003
# ╟─248ac6a0-d3a1-4a12-90e2-b31a70000004
# ╠═248ac6a0-d3a1-4a12-90e2-b31a70000005
# ╟─248ac6a0-d3a1-4a12-90e2-b31a70000006
# ╠═248ac6a0-d3a1-4a12-90e2-b31a70000007
# ╠═248ac6a0-d3a1-4a12-90e2-b31a70000008
# ╠═248ac6a0-d3a1-4a12-90e2-b31a70000009
# ╠═248ac6a0-d3a1-4a12-90e2-b31a70000010
# ╟─248ac6a0-d3a1-4a12-90e2-b31a70000011
# ╠═248ac6a0-d3a1-4a12-90e2-b31a70000012
# ╟─248ac6a0-d3a1-4a12-90e2-b31a70000013
# ╠═248ac6a0-d3a1-4a12-90e2-b31a70000014
# ╟─248ac6a0-d3a1-4a12-90e2-b31a70000015
# ╠═248ac6a0-d3a1-4a12-90e2-b31a70000016
# ╟─248ac6a0-d3a1-4a12-90e2-b31a70000017
# ╠═248ac6a0-d3a1-4a12-90e2-b31a70000018
# ╟─248ac6a0-d3a1-4a12-90e2-b31a70000019
