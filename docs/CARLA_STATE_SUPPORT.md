# 对齐天气后的纯离线状态/目标支持审计

沿用6b06e48保存的NEXT_OFFLINE_PROTOCOL：40个已用DEV查询（当前天气诊断的
Town01_saved_full配置、4episode各前10帧），对照既有合法TRAIN road20教师左右
各前10帧，共20参考。只使用已保存fresh输出/conv3/dense48特征，不运行网络、
训练、仿真或未来测试；不选择新数据、不放宽容差，权重和旧分数不变。

冻结规则：同方向，速度差<=.15m/s、横向差<=.06m、航向差<=1.5°（环绕角）、
进度差<=.25m、static desired转向差<=.02、教师追踪点局部曲率差<=.01/m，六项
必须同时通过。距离为各残差/容差的平方和，候选并列取最早参考源帧。不用图像、
特征、预测或误差选邻居。原始40×20至多800比较，同方向400；每个DEV episode
至少5个不同查询源帧匹配。参考复用允许但单列唯一参考数和次数，不能称独立样本。

全4episode达到支持量后，若两次左DEV的匹配MAE比对应参考MAE高>=.03，支持
“粗状态/目标和天气匹配后仍有左侧映射转移差距”的局部假设；否则不支持该具体
差距。支持不足则不做主要效应结论，不靠放宽门槛或重复帧凑数。每个失败查询
记录最近不合格候选、各字段残差与违反条件，报告单字段和联合支持覆盖。

方向、横向/航向/进度、曲率及教师目标来自仅诊断GT；速度是实际自车可用传感器。
模型仍只有原RGB/速度/command2，GT没有进入模型，本轮也不执行模型。局部曲率
按生产rear-axle教师追踪点前后路点的yaw/弧长定义，旧raw/desired在记录3D上
重算核验。所有60帧的14个实测天气字段、相机/安装/物理/步长须先一致；缓存
上下文hash、模型文件SHA及旧重放proof核验后才允许匹配。

匹配是近似车道相对状态，不是跨地图完全相同物理场景或严格相同输入。路段s
原点、采样、未匹配运动状态和渲染历史可能仍混杂；每方向仅1个TRAIN episode，
近邻重用与连续帧相关。即使视觉/嵌入差大，也不能唯一归因为外观或严格不可辨识。

执行前冻结输入/协议/源快照；一次运行<=60秒，证据<=64MiB、空闲>=15GiB。
保护旧raw/日志/checkpoint，不覆盖分析或修改旧证据。无新GPU任务、容器、网络、
依赖安装、费用、安全设置、推送或上传。

```bash
python3 e2e/carla/state_support_audit.py --action freeze --base .. \
  --output ../carla-state-support-evidence/run-v1
OPENBLAS_NUM_THREADS=1 python3 e2e/carla/state_support_audit.py --action run \
  --output ../carla-state-support-evidence/run-v1
python3 -m unittest discover -s e2e/carla -p 'test_state_support.py'
```
