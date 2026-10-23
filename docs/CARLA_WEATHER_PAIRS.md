# 完整天气的8次配对DEV诊断

本阶段严格执行64db8a3的`NEXT_WEATHER_PROTOCOL.json`，不训练、不改三个冻结
权重、不使用未来测试。旧跨地图结果保留为存在天气混杂的真实观察，不重写成绩。

已使用Town02DEV road17左右方向×两重复×两天气配置共8独立reset，顺序及种子
沿用草案（1404101–104、次序种子1404000），每次<=32准备tick+20主控制步。
原初始位置、偏移0/航向0、nominal2.5、整车合法与3连续就绪条件保持。教师真正
执行动作，三个模型仅影子推理RGB/水平速度/导航；不接受模型ROLL，不把此窗口
记作模型闭环成功或教师全路完成。正式64×40RGB/Epic、x1.5/z1.6、dt.05不变。

两份完整14字段来自保存的原生Town01/Town02值：相同云/太阳等字段，差异仅为
积水40↔0、风30↔10、雾距.75↔60、雾衰减.1↔.9。两者均显式complete-v1；
Town02值代表原继承条件，Town01值为对齐条件。每帧实际读回必须全14字段与声明
最大差<=1e-4，缺字段或不符立即失败。元数据保存声明、读回、相机/物理/完整3D、
原始BGRA/RGB及时间戳，不能仅凭相同配置认定天气控制成功。

全部8次就绪、4个初态配对通过后才比较主要效应，全部失败仍保留。原配对容差为
速度.15m/s、进度.25m、横向.06m、航向1.5°、z.02m、pitch/roll各.5°；同seed
不代表同像素，主窗口后续状态差另行量化，不能当严格静态像素反事实。

主要前10步fresh转向MAE对比真实static desired教师目标：delta=对齐误差−原条件
误差。两重复左delta<=−.03且两重复右delta<=.01支持局部天气字段组合效应；
4对abs(delta)<.01不支持此处大效应；其余混合/不确定。不挑最好重复、不延长
窗口或追加reset。分析全部三个模型，并记录像素RMS、conv3/dense48特征RMS、
输出变化、目标变化、明显反号、教师实际路线进度/横向航向误差、碰撞压线及延迟。
只两重复/方向，不能做普适统计或拆开4个天气字段的独立效应。

离线各模型全批重放核验实际输入hash/输出、保存特征并验证参数不变；无优化器。
预算新阶段(证据+本任务容器可写层+20MiB日志余量)<=256MiB，旧证据累加总计
<=2GiB，空闲>=15GiB，已有runtime启动要求>=40GiB。仅已有官方0.9.16镜像/本机
25200/1和本任务容器；不下载、改系统/安全设置或影响其他作业。完成自动清理。
所有结果/录像/模型只本地，不推送上传。

```bash
python3 e2e/carla/weather_pair_experiment.py --action freeze --base .. \
  --output ../carla-weather-pair-evidence/run-v1
JULIA_DEPOT_PATH=/tmp/juliafun-depot:/home/ubuntu/.julia JULIA_PKG_OFFLINE=true \
  python3 e2e/carla/weather_pair_experiment.py --action run \
  --output ../carla-weather-pair-evidence/run-v1
python3 e2e/carla/analyze_weather_pairs.py --compare \
  --run ../carla-weather-pair-evidence/run-v1
```

已有输出禁止重复run或覆盖比较，所有源文件/输入/模型SHA在执行前冻结。若协议
门槛未过，只报告失败，不把缺失/不匹配的配对筛掉后宣称天气改善。

启动记录：run-v1在Julia发送首条RESET之前因内部caseID含大写/数字被原协议拒绝，实际reset/actor均0，容器已清理。保留失败；改用小写字母标签aligned/inherited并添加连接server前检查，run-v2仍执行原8条件、相同种子/次序/天气/阈值，不增加任何实际reset。
