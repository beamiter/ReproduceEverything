# 固定天气、全新右弯恢复状态的影子诊断

本轮验证具体假设：即使保持原TRAIN天气，较晚进度、负航向的新右恢复状态仍可能令两个冻结模型输出正转向。数据明确为假设驱动开发诊断，不是TRAIN、盲测或保留集；不复制已有开发帧、控制序列或精确3D起点，不训练、不部署模型。

## 运行前冻结合同

只用原合法TRAIN路段Town01 road13 right的完整路线和正式相机/物理设置，保留原arc坐标。2个名义进度2.5/6.1m×2航向扰动+5/-3°×3横向偏移区组+.66/+.70/+.74m，共12次独立车辆/传感器reset；固定shuffle seed924000，reset seed922001至922012，天气单独固定recipe321012。航向幅度不对称、进度同时改变曲率/位置，不能宣称只改变符号或单独进度。所有实测残差完整报告，不剔除不匹配对。

每次先28帧brake-held暖机，沿车身实测yaw调用一次官方`set_target_velocity`设3m/s，再提交0转向/0油门/0刹车推进1个真实物理tick；这个准备tick计为100动作上限中的第1步，其后最多99个teacher动作。初始速度是人工诊断设置，受实际物理摩擦影响，绝非模型自然加速；详见[CARLA0.9.16官方API](https://carla.readthedocs.io/en/0.9.16/python_api/#carla.Actor.set_target_velocity)。不启用constant velocity、不回放轨迹或静态图片。

两个已冻结old_two/new_six checkpoint每个当前RGB各做一次影子前向，只读RGB、实测速率、导航2；teacher原始/static desired/受限目标和地图真值仅初始化、教师与评估使用，不进入模型。实际STEP只允许无参数teacher驾驶，sidecar拒绝模型控制。记录原生BGRA/RGB、实际Float32输入/上下文hash、完整车辆/相机3D/速度、全天气、时间戳、原始/静态/受限teacher及实际提交控制，未命中目标/安全终止也保留。teacher恢复不计模型闭环成功。

预定义主要窗口为每reset前10个teacher源帧；速度[2.75,3.25]m/s、CTE[.55,.9]m，early进度[1.8,3.8]、late[4.8,7.8]m；负航向[-.15,-.02]rad、非负[0,.15]rad。只有实际teacher desired<-.02的帧进入负纠偏反号，预测>0是原反号，>.05是明显反号。每个episode至少3个合格帧才有足够目标覆盖；连续必须source帧号相邻，不跨未命中帧或reset连接。其他全轨迹指标为次要描述，不用它们替换失败主要窗口。

按模型判断：3个late_negative reset全部有足够目标且每个至少3连续明显反号，支持局部固定天气现象；若全部足够且所有合格预测<=0，构成对统一正预测的反证；否则报告mixed或insufficient_target_coverage。不给未命中episode补reset，不能只报成功子集或将相邻帧当独立重复。跨stage/heading的效应仍需预定义配对质量支持，观测支持也不等于唯一根因/驾驶提升。

同block/heading的early-late比较、同block/stage的heading比较各6对。第一准备帧测量nuisance门槛：速度差<=.15m/s、CTE差<=.06m、pitch/roll<=.5°、z<=.02m；stage对额外heading差<=1.5°，heading对额外进度差<=.25m。完整3D位置和姿态差仍报告；stage位置/曲率和heading水平是有意差异。全实测天气数值字段漂移<=1e-4，相机/内在物理相同，同seed或天气不代表相同像素/渲染历史。教师反馈后的轨迹不再严格匹配，不能混称成对状态。

上限：12reset、每次1准备+99teacher动作，总源观察<=1188、在线前向<=2376、原生捕获<=1536（含336暖机）。离线对所有记录源帧每模型额外1个batch重放（最多2前向），核验原始输入hash和预测误差<=2e-6；无梯度/更新。native stage1800秒、offline每stage600秒。新增文件+容器可写层+20MiB日志预留<=2GiB，至少15GiB可用且不降低原40GiB启动门槛。

使用已安装固定digest官方CARLA0.9.16、Epic、空交通/绿灯，不测交通合规；仅本任务容器与loopback25200/25201，不拉镜像、不改daemon/权限/驱动/网络。结束清理本任务actor/容器，恢复天气/世界设置，保留全部原始证据和成功单道路模型，不推送上传视频、模型或数据。

## 入口

`state_probe_experiment.py --action freeze --help`给出已有road/run-v1、matched/run-v1、client、Julia路径；冻结后用`--action run --output <冻结目录>`执行唯一有限流程。已有collection/collection-server输出拒绝重启，不包含训练入口。`run_carla_state_probe.jl`区分实际collect与离线replay；`analyze_state_probe.py`核验原生契约与预定义episode级结论。

## 2026-10-22 实际执行：主要假设未能验收

唯一一轮12/12reset完成：777个teacher源观察，1554次在线单帧影子前向；1125次真实相机捕获=336暖机+12速度准备+777teacher反馈。共789个post-warmup动作，未加第13次reset。两个模型从未控制车辆，无训练、优化器更新、保留测试、发布或上传。

原生BGRA→RGB→Julia实际张量/上下文hash、source/label/提交/下一反馈时序、完整车辆与相机3D和实测全天气核验通过。离线每模型1个777帧batch重放，共2前向，最大预测差旧2.384e-7、新1.937e-7（低于2e-6）；合计1556次前向调用、3108样本-模型经过。模型文件和参数hash不变。

两模型预注册结论均为**insufficient_target_coverage**。主要前10源帧共120个，实际有103个teacher desired<-.02，但全12reset的speed门槛命中均0；因此联合状态/负目标合格帧0，不是teacher没有负目标。请求3m/s后实际准备速度仅1.65784–1.65905m/s，前10帧全部速度范围约.29988–1.65905m/s，未达到[2.75,3.25]。原生snapshot水平速度模与日志速度误差0，排除了把speed/8误当实测速度的单位错误。

单次set_target_velocity并不保证持续实际速度，官方API在物理步前设目标，物理后仍有外力影响；本次未记录原生Vehicle.get_control读回或轮速，不能唯一归因某个摩擦、制动/传动因素。实际控制证据是服务端成功接收的teacher提交台账、下一帧原生运动与时间；不是轮端执行器读数。没有事后放宽速度门槛或挑选后期帧替代主要窗口。

| reset（固定顺序） | teacher步 | 准备速度m/s | 准备进度m | 准备heading rad | 主要合格负目标 | teacher终止 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| probe_a_early_negative | 30 | 1.658633 | 2.649196 | -0.113343 | 0 | heading/corridor安全终止 |
| probe_c_late_nonnegative | 99 | 1.657840 | 6.209223 | 0.087263 | 0 | 99步预算截断 |
| probe_c_early_nonnegative | 32 | 1.658971 | 2.654784 | 0.026289 | 0 | heading/corridor安全终止 |
| probe_a_late_negative | 99 | 1.658216 | 6.209450 | -0.052358 | 0 | 99步预算截断 |
| probe_b_late_negative | 99 | 1.658215 | 6.209451 | -0.052358 | 0 | 99步预算截断 |
| probe_a_late_nonnegative | 99 | 1.657856 | 6.209222 | 0.087267 | 0 | 99步预算截断 |
| probe_a_early_nonnegative | 35 | 1.659051 | 2.649911 | 0.026291 | 0 | heading/corridor安全终止 |
| probe_c_early_negative | 27 | 1.658629 | 2.654075 | -0.113342 | 0 | heading/corridor安全终止 |
| probe_c_late_negative | 99 | 1.658216 | 6.209450 | -0.052358 | 0 | 99步预算截断 |
| probe_b_early_negative | 27 | 1.658628 | 2.651636 | -0.113342 | 0 | heading/corridor安全终止 |
| probe_b_late_nonnegative | 99 | 1.657857 | 6.209223 | 0.087268 | 0 | 99步预算截断 |
| probe_b_early_nonnegative | 32 | 1.659008 | 2.652346 | 0.026290 | 0 | heading/corridor安全终止 |

早段6例触发heading/corridor终止，后段6例在99教师步上限停止；0碰撞、0lane-invasion，后段6例teacher恢复标志为真但均未完成路线终点。这些是teacher数据生成表现，不计模型恢复或驾驶成功，不能以零碰撞掩盖未完成/状态未命中。

### 配对残差与原生条件

12对中仅6个同stage航向对通过nuisance门槛；6个早/后stage对全部失败，实测relative heading差3.4936–3.4942°，超过预注册1.5°，其余速度差最大.001195m/s、CTE差.001613m、pitch差约.018°、z差<.0004m。名义yaw相对插值段切线设置，准备tick跨离散route段后，early参考切线转约3.494°而late未发生同样变化；body自身yaw只变约.0002°。这是实测/参考几何诊断，不把名义初始yaw当作采样时已匹配航向，也不声称唯一物理因果。stage位置/曲率变化和非对称+5/-3°仍是既定混杂。所有失败对、完整位置与姿态残差都保留。

本轮所有实测天气数值字段最大漂移0，recipe三参数最大差7.57e-6；相机默认属性/内在车辆物理一致，camera mount矩阵最大误差1.410e-6。实际沿用原TRAIN seed recipe三参数，但旧TRAIN完整实测天气缺失，不能保证全部字段与旧TRAIN相等；同天气不意味着同像素、曝光/sky内部历史一致。原图、capture/frame ID和时间戳完整保存。

### 次要观察，不替代主要结论

全轨迹共有169个teacher desired<-.02源帧，旧模型原正预测1、新模型0，明显正预测（>.05）均0；旧模型的唯一原反号是小幅预测，不能夸大为明显执行危险。原始/static/rate-limited teacher标签都保留，不根据右弯名称假定正转向。上述帧速度/状态不同且相关，不能视为预注册假设反证、模型学会恢复或独立盲测。各episode错误幅度/连续源帧跨度、全部延迟（含首个JIT）在native-analysis.json，不挑最佳reset。

本轮结论是**未能命中目标条件，原假设未被有效验证**，不是支持、反证或模型验收成功。程序和原生/重放核验完成，实验有效性受速度准备与配对航向条件不成立限制；这不是执行器离线、权限拒绝或网络阻塞。后续唯一优先项：先在单一有界reset中校准状态准备并读回原生控制/速度，证明至少3个连续实测源帧满足同一速度/航向/进度窗口，再设计下一轮假设测试。不能仅把设置速度命令当达标，更不能本轮继续补跑。

## 回归与资源收尾

894项相关本地回归通过（core525、相关Julia261、Python108）；另有777条原生动作/输入审计、1125次真实捕获核验及两次离线batch重放。未重跑完整神经E2E594、embedding/diffusion、Julia1.10矩阵或额外真实失败注入（12reset预算已用尽），未启动模型闭环或保留集。22份旧清单36869文件及成功模型保持。

2秒监控采样的新增峰值167250227字节（约159.50MiB，含容器可写层和20MiB日志预留），低于2GiB；最终资源快照可用202787848192字节（约188.86GiB）。仅本任务容器停止/移除，原ID inspect返回no such object确认不存在，actor0、世界设置/天气恢复，无本任务进程或25200/25201监听。没有删除旧证据、付费、系统安全配置修改或上传。执行/权限无阻塞；科学判定受实验条件不足限制，不能宣称假设已被验证。
