# 完整实际优化512帧：覆盖与条件误差审计

沿用9835369的NEXT_ACTUAL_TRAIN_PROTOCOL，全部512行取自冻结fresh实际优化
manifest，不再用20帧来源窗口代替优化集合。40个对齐完整天气的已用DEV查询、
六项容差、距离、每episode最低5不同源帧及左差距>=.03主要判据保持不变。
不训练、不仿真、不新增数据或未来测试；已有缓存齐全时不执行新模型前向。

先逐帧核验：manifest全局数据索引必须对应原loader拼接的实际dataset/frame/
control行，split=train，原生episode/case/驾驶来源、源/目标帧、RGB/速度/标签和
完整策略输入hash一致。原生GT重算static desired及匹配曲率，GT只用于诊断，
不进入策略。当前模型文件SHA、参数SHA、缓存proof与训练结束预测逐项一致；
512帧无重复，DEV输入与其无hash交叉。所有实测14天气字段、相机/物理/安装/
步长须先一致，不默默剔除不合条件的参考帧来虚构完整覆盖。

逐帧曝光不只读summary：用原Julia1.12.6/64位MersenneTwister、order_seed1209001、
512槽位/batch64重放800更新的采样，核验两臂共1600个真实slot_order_sha256及
累计曝光日志；再把槽位对应回manifest行。此步骤不加载模型、不求梯度或更新。
保存512行曝光及proof，若与原日志不符则禁止覆盖评分，不重新训练。

固定匹配：同方向，速度.15m/s、横向.06m、航向1.5°、进度.25m、教师目标.02、
追踪点局部曲率.01/m，六条件同时通过。归一化残差平方和选择、并列最早参考帧，
不按像素/特征/预测/误差选择。40×512最多20480组合（同向更少），一次<=60秒，
输出<=64MiB、空闲>=15GiB，不放宽阈值、重复帧或扩充到未优化的来源图像。

左右分别报告实际优化池/教师与learner/episode/曝光、有效匹配及匹配误差，直道
完整核验但没有对应DEV查询。全4DEVepisode达到5帧支持量后，两次左误差差距
均>=.03支持限定的残余转移缺口；支持不足则报告缺证。近似车道状态、局部曲率
及目标匹配不等于完全相同场景，连续帧和参考复用不等于独立事件。

复用原固定匹配器，只为完整优化池调整范围说明；旧20窗口结果不改。缓存缺失/
错位应显式失败，必要的新冻结前向另行记录；本实现预期现有512输入缓存齐全。
原始日志、checkpoint和旧证据只读。无GPU任务、容器、外部服务、依赖安装、
费用、安全设置、推送或上传。

```bash
python3 e2e/carla/actual_train_support.py --action freeze --base .. \
  --output ../carla-actual-train-support-evidence/run-v1
OPENBLAS_NUM_THREADS=1 python3 e2e/carla/actual_train_support.py --action run \
  --output ../carla-actual-train-support-evidence/run-v1
python3 e2e/carla/actual_train_support.py --action describe \
  --output ../carla-actual-train-support-evidence/run-v1
python3 -m unittest discover -s e2e/carla -p 'test_*.py'
```

freeze先记录协议、再核验采样和全部谱系，源文件/输入hash及原始快照在评分前
封存；输出目录已存在时不覆盖，分析只运行一次。不能把覆盖审计当作驾驶收益。
