# Measured state preparation calibration

This diagnostic follows the failed 12-reset `CARLA_STATE_PROBE.md` experiment.
That original run is immutable: no primary target was hit because the measured
speed was below 2.75 m/s. Its submission ledger had positive throttle and zero
brake, but no native control getter; the mechanical cause is not identified.
Early/late heading pairing also failed when the early preparation crossed a
piecewise reference tangent boundary (~3.49 degrees).

The new protocol first freezes **four resets, at most 20 preparation physics
ticks each, zero model inference**. The same original TRAIN right-road route,
weather recipe, baseline RGB camera and physical configuration are retained.
This is hypothesis-driven development state calibration, not an independent
test, training data or autonomous driving evaluation.

Preparation starts with the original 28 brake-held warmup frames at the center
start. A fixed manual first gear and the original teacher speed/steer controller
roll naturally toward 3 m/s. Two consecutive measured speeds in [2.75,3.25]
must occur by preparation tick 16. There is no raised velocity request.

After natural roll-in, exactly one declared artificial reanchor places the body
on a kinematic backprojection of the intended ready state. Landing is .05 m
before the end of the polyline segment containing the old nominal progress;
offset is .70 m, assigned heading -3 or +5 degrees. Velocity norm is capped at
the lesser of measured speed and 3 m/s; angular velocity is set to zero once.
Settled height, pitch and roll are retained. This initialization uses simulator
truth and is explicitly not autonomous recovery. It assumes no exact physical
result: subsequent observations decide readiness.

The automatic original teacher then drives **without any pose/velocity clamps**.
Three consecutive free captures must satisfy all old speed, lateral, progress
and signed heading bounds, plus assigned heading residual <=1.5 degrees,
height drift <=.02 m, pitch/roll drift <=.5 degrees and no terminal event.
Failed observations clear only the ready streak, never the preparation counter.
Main labels/teacher steps are prohibited until the gate passes. Policy control
commands are always prohibited. Every command, cached native control readback,
full pose, reference-relative state, raw BGRA and decoded RGB is retained.

Acceptance requires all four resets plus both stage and both heading nuisance
pairs to pass the pre-registered limits. Native frame, decode, submission,
weather/configuration and gate replay checks must pass too. Failure stops this
round; it cannot trigger alternate preparation methods or additional resets.
Only acceptance permits freezing a separate v2 12-case teacher/shadow retest,
with <=20 preparation ticks and <=100 main teacher steps per reset. Original
primary metrics and all failed/target-missed resets must be preserved. A state
calibration pass alone says nothing about either policy's predictions or driving.

The [CARLA 0.9.16 API](https://carla.readthedocs.io/en/0.9.16/python_api/)
documents `set_transform` as teleportation and target velocity as applied before
physics and subsequently affected by external forces. `get_control` returns the
last tick's cached control; this diagnostic records it separately from the
successful batch submission ledger. Manual gear shifting is an actuator command,
not a vehicle physics parameter modification. Default camera postprocessing is
unchanged; neither seeds nor equal state imply equal rendered pixels.

Run from the repository with the already installed official wheel directory:

```sh
python3 e2e/carla/ready_experiment.py --action freeze --output ../carla-ready-evidence/run-v1 --road ../carla-road-evidence/run-v1/train-catalog.json --client ../carla-client
python3 -m unittest discover -s e2e/carla -p 'test_ready.py'
python3 e2e/carla/ready_experiment.py --action run --output ../carla-ready-evidence/run-v1
```

The final command uses the existing pinned official image, Epic rendering,
task-owned container and loopback ports 25200/25201, and refuses an existing
run. It performs no image download. New file/container space is bounded at
2 GiB, with >=15 GiB remaining (the runtime additionally requires >=40 GiB
before startup). On completion it releases its actors/container and saves
`native-audit.json` including gate replay and pairing failures. No checkpoint is
loaded or changed; no training, heldout evaluation, publication or upload occurs.

## 2026-10-22 实际结果：校准未通过，按合同停止

冻结协议SHA-256：`82c5455560eb250bb570604210910917812a9073af69794805ddf8b05d06f58b`。
唯一一轮4/4独立actor/sensor reset已完成；每条28暖机+16准备tick，
共176次真实相机捕获、64个教师准备动作。校准ready为0/4，条件复测为0/12，
主窗口、模型加载/前向、训练、保留测试、发布和上传均为0。

| 固定顺序/seed | 目标条件 | 准备tick | 最后实测速度m/s | 实际路线进度m | ready |
| --- | --- | ---: | ---: | ---: | --- |
| 1 / 934001 | 后段/非负航向 | 16 | 2.294271 | .735918 | 否 |
| 2 / 934002 | 早段/负航向 | 16 | 2.294271 | .735918 | 否 |
| 3 / 934003 | 早段/非负航向 | 16 | 2.294271 | .735918 | 否 |
| 4 / 934004 | 后段/负航向 | 16 | 2.294271 | .735918 | 否 |

所有滚入都从同一中心状态开始，实际车辆/传感器独立重置；由于自然速度
未在预定第16tick前连续两帧达到[2.75,3.25]，后续唯一一次重定位未执行。
因此这不是已经得到四种目标状态的对照：0种目标状态被准备完成。
四对nuisance比较因ready均为假而失败，即使结束时状态数值相同也不算配对成功。
航向跨段修正、人工重定位及自动挡自由验证路径仅通过几何/契约单元测试，
本轮没有实际执行，不能宣称航向配对问题已解决。

第1/2/3/8/12/16准备tick的实测速率约为
.000034/.000003/.0342/.8362/1.5864/2.2943m/s。
成功提交的每个动作与缓存控制读回在float32精度下完全相同：手动一挡、
油门.600000024、零刹车，首个动作前读回仍是暖机brake1。
这补全了旧轮缺少的可见控制证据，未发现缓存读回仍保留刹车，但不能据此
证明轮端刹车力、轮胎、发动机/传动状态或旧轮速度跌落的唯一原因。
没有提高设速、改变正式物理或相机设置、放宽门槛或将剩余4tick改作额外加速。

这次准备方法为重定位+3个自由就绪tick预留4tick，将滚入截止固定在16。
结果证明该具体时间分配未通过，不证明20tick内所有准备方法都不可能成功。
旧轮的3.49度误差与参考切线跨段证据仍成立；本轮没有到达后续验证状态，
不能支持/否定策略正预测假设，也没有驾驶或泛化改善结论。

### 原生检查、审计修复与回归

176捕获BGRA→RGB/hash、传感器/世界帧与时间、64条source→提交→下一实测
账本和就绪门槛离线重放通过。直接从snapshot重算速度、进度、相对航向及
CTE，最大误差均0；天气数值漂移0，相机/记录的内在物理配置一致。
每个episode均44张不同hash的RGB，保留完整3D与控制记录；不同像素不作为
模型测试，且相同运动不意味着相同渲染历史。

最初离线审计在控制比较处误报：Python float64提交账本与官方
`VehicleControl` float32字段最大差2.384185793e-8，超过原错误的1e-9容差。
已修正为**精确float32类型转换后相等**，增加回归，并仅重跑离线审计，
没有重新启动CARLA或修改任何物理状态阈值。原合同、执行源码快照、初次错误
和后续auditor修订均保留。native子进程exit0；首次收尾auditor退出1，
修复后离线检查通过。当前代码另外阻断直接`advance`入口的准备绕过；其
拒绝路径为单元测试证据，不冒充本轮真实RPC失效注入。

本地903项相关回归通过：core525、相关Julia261、Python117（含本轮9项）。
Python首次受限sandbox运行的两项socket测试遇PermissionError，之后在正常
授权的本机loopback执行环境中117项全通过；无审批拒绝或待定操作。
未重跑完整神经E2E594、Julia1.10、embedding/diffusion、额外真实失效注入、
模型推理重放、模型闭环或保留集，远端CI未触发。就绪判断重放不是策略重放。

23份旧交付清单39376文件hash均保持，成功单道路9/9模型和两个候选均未改。
2秒监控采样新增峰值144455388字节（137.76MiB，含容器可写层和20MiB日志
预留），小于2GiB；清理后可用202766782464字节（约188.84GiB）。
本任务actor0、天气/世界设置恢复；容器
`48816cde160f6f2a0440c1472780f4372ce2b5fdc60f243ee171be85b2790f93`
停止并移除，inspect返回no such object，无本任务进程或25200/25201监听。

证据仅本地：`../carla-ready-evidence/run-v1/`包含冻结合同、原始帧、准备账本、
ready失败、全部配对残差、执行源码快照、审计修订和清理；根目录
`independent-certificate.json`、`previous-preservation.json`和回归日志记录独立
重算与旧证据保护。下一轮应先依据已记录的启动速度曲线，重新事前论证允许的
准备时间预算；保持3m/s和原状态门槛，不能提高设速或把额外加速藏进暖机。
本轮到此停止，阻塞是实验准备协议未达标，非GPU/执行器/权限故障。
