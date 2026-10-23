# 有界相机故障后的物理仿真停车

本实验与学习分开，不运行神经策略。固定Town01road22双向直道、原正式相机/物理和
天气，在实测就绪/fullfootprint后注入4次故障（缺帧和仅陈旧真实帧各2），每次随后
单独显式RESET恢复，共8次reset。每次准备<=32tick，刹车观察<=30tick；不自动重试。

故障通过消费并保存本次真实匹配图像，然后给原matching_frame传递空队列或上一张
真实图像触发；明确是受控故障，不是渲染器故障或伪造视觉策略输入。Python capture
失败路径请求全刹车并锁存；正油门动作尝试必须被拒绝且不得推进world。之后仅通过
物理tick/健康传感器观察保持刹车，不调用策略或teacher控制。记录实际速度、路径
停止距离、车速下降和world时间。验收水平速度<=.05m/s且3D速度<=.07连续3tick，
<=30tick及路径<=3m，无碰撞压线，直到显式RESET前故障锁存。恢复另需整车就绪及
一次明确常量控制得到真实下一帧；该动作不是模型驾驶成绩。

RPC方法/STOPPED命令确认本身不等于物理停下，本轮实际测量后才报告仿真停车。
仅这个低速、固定摩擦/动力学、同步CARLA的故障子集，不是实车/任意故障认证。
所有失败、丢弃的原生BGRA及刹车期间相机/姿态/控制证据保留本地。旧证据累加预算
2GiB、空闲>=15GiB（运行前>=40GiB），任务容器自动释放，无上传/推送/付费或系统修改。

v1实际4/4锁存并显式恢复，但0/4在原30tick/3m门槛内停车：1.5秒仍约2.08–2.15m/s，
路径3.63–3.69m，原生读回一直油门.09–.10、brake0。保留失败，未延长预算/改阈值。
发现紧急路径用direct apply_control，而准备走batch；官方0.9.16 Vehicle.cpp中
ApplyControl按sticky客户端上次direct命令去重。暖机direct全刹车缓存不会被后续batch
油门更新，故同样全刹车被跳过。GetControl另从worldsnapshot读取，证实并非仅日志误差。
修复为无条件ApplyVehicleControl batch并检查响应，保持sticky/车辆配置不变；新增
显式缓存陷阱unitfixture。v2只更换此提交路径，故障/种子/预算/门槛不变，单独保存。
来源：https://raw.githubusercontent.com/carla-simulator/carla/0.9.16/LibCarla/source/carla/client/Vehicle.cpp

v2实际通过4/4：9tick/0.45s内连续三帧确认停稳，路径.667131–.714478m，实际读回
brake1/throttle0、速度下降至预定阈值；故障锁存、正油门拒绝且不推进world、4次显式
RESET及有限控制反馈均通过，无碰撞压线。460个正常审计捕获加4个特意丢弃保存的
真实传感器帧，模型前向/训练0。v1为544+4捕获、0/4停车，原样保留；这是确定的
提交路径修复对照，不能把fakeactor单测的请求成功混作物理成功。Python145项通过。
两轮全部actor/container/settings/weather清理恢复；后续学习另有冻结协议，不改旧模型。

后续只读核验补充适用范围（未重跑）：急刹触发瞬间4次实测水平速度为
2.809108/2.834171/2.834171/2.809108m/s（约10.1–10.2km/h），不是高速验收。
使用Town01road22双向直道、Tesla model3质量1845kg、轮胎tire_friction3.5、
0.05秒同步步长、原64×40前视RGB/Epic、无动态交通。完整天气保留在episode.json，
其中wetness0、precipitation0、precipitation_deposits40、wind30。
9tick停止时间含连续3帧低速确认；故障为消费真实相机帧后的受控队列注入。

修复位于`e2e/carla/sidecar.py::CarlaEnvironment.emergency_stop`，原始本地提交
fdd675461bb036f792f138a437010b7d624dd23f。direct Vehicle.ApplyControl客户端sticky
缓存保持暖机brake1，batch油门不更新缓存，后续同值direct急刹不发RPC。不是
调大制动力、延长预算，也不是单纯getter一帧延迟。现无条件batch ApplyVehicleControl
并要求恰好一条成功响应，随后另以物理tick测停车。4/4不能推广成高速、弯道、
其他摩擦天气、实车、控制通道丢失或任意故障安全证明。
