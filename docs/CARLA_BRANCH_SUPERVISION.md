# 固定镜像推理，只改变训练监督

基于`1cd1914e1d54d216aa6dd12c6b19e015cbebe762`，独立工作树/分支。原镜像候选反号审计未发现生产实现错误；本轮检验训练监督假设，不修改旧证据或成功9/9、12/12模型，不推送/上传。

令`a=f(x)`、`b=T f(Mx)`，两臂推理始终使用`p=(a+b)/2`；转向反号，纵向保持，导航左右交换。架构与36626个初始参数均相同，初始化用既有原始multi-road checkpoint `4a2fbf6...`，不从失败候选继续训练；两臂独立新Adam状态、初始函数逐位相同。

- 对照：原`MSE(W*(p−y))`，继续调用原`reflection_loss`。
- 候选：`[MSE(W*(a−y))+MSE(W*(b−y))]/2`。
- W固定为diag(1,.2)，目标为原静态限幅teacher steer和throttle−brake。候选代数上等于对照损失加`MSE(W*(a−b))/4`，这是唯一监督干预，无新增可调系数。

TRAIN512/16episode、原图/标签/hash及顺序不变；已用DEV40/4episode（左右各20）不参与优化，不是新独立测试。仅RGB当前帧、实测速率/8、导航进入网络，过去帧/GT/teacher状态不进推理。无增强/重采样/新增采集。

运行前CPU/数值梯度、同初始化/推理、损失恒等式契约必须通过。每臂最多800更新、batch64、Adam lr .0003、顺序seed1731001；两臂共享优化时间≤180秒（含首个真实更新JIT），整进程≤600秒。不重启、追加seed、延长轮次或按DEV选择中间checkpoint。原始分数、失败、实际预算及来源始终保留。

单独报告两支与合成输出的TRAIN/DEV左右、teacher/learner、目标符号组MAE/max/原始及明显反号（|目标|>.02、|预测|>.05），误差抵消、分支分歧和loss恒等式。原审计说明公共模态可在投影中取消，因此分支误差下降只作操纵检查，不是驾驶/泛化成功。

沿用既有DEV门槛，禁止调整：候选最终合成转向左右各比同预算对照MAE下降≥15%、各MAE≤.04、各max≤.15，纵向MAE回退≤.02，明显反号不增。无论门槛通过与否，本轮均不自动启动CARLA：失败停止并报告；通过先冻结模型/配置并报告，由父线程决定必要实际闭环。保留TEST不读、不运行；承认反复使用DEV的选择偏差。

两臂同视图/样本曝光，检查真实CNN梯度及更新、checkpoint/optimizer保存重载、逐批顺序hash、每槽曝光和单帧/批前向。相同对照还与先前冻结均值监督候选作重放一致性核验，不用其DEV输出挑选新种子。CPU/契约异常停止依赖动作，不盲重试。

新增空间≤64MiB、空闲保留≥15GiB，仅现有本地CPU与依赖；无GPU/服务器启动、下载、付费资源或安全/账单修改。输出必须全新，旧目录拒绝覆盖。

```bash
python3 e2e/carla/branch_supervision_experiment.py --action freeze --base .. --output ../carla-branch-supervision-evidence/run-v1
python3 e2e/carla/branch_supervision_experiment.py --action run --output ../carla-branch-supervision-evidence/run-v1
```

这两条仅离线，权重和原图不入Git。完整回归按修改范围执行，所有结果与完整本地SHA在交付报告记录。
