# 嵌套样本规模的离线学习诊断

基线915b61e348393ee01d9d02163ccb05ba329e942c，独立分支codex/carla-sample-scale-20261022。执行器、工作树、无重复任务和资源已核实。本轮不启动CARLA/保留测试，不推送上传，不替换成功模型，不搜索超参。

## 冻结设计

旧raw a85已经看过原TRAIN语料，若拿其中episode作开发不能继续用其权重而声称初始化隔离。本阶段固定seed77001创建原VisualDrivingPolicy(navigation=true)，36626参数，保存一次随机初始snapshot，四层都从该权重深拷贝开始；原架构、原始RGB/速度/导航、原desired目标、原损失及Adam lr=.0003不变。与上一warm-start 8帧的更新数不直接可比。

来源仅旧audited TRAIN：teacher-data6460帧和dagger-data1022帧。TRAIN episode：teacher左右center以及right_thirteen_forward_right、left_thirteen_reverse_left，learner左右对应扰动episode（right_thirteen_forward_right、left_thirteen_reverse_left）。DEVELOPMENT episode：teacher right_thirteen_forward_left、left_thirteen_reverse_right，以及learner左右center。源dataset+episode组合完全不交叉。

只纳入speed>.5m/s帧。训练池左460/右302，足够左右各256组成512；开发四个side×driver组均≥24，固定每组等距取24，共96帧（左/右各48）。这些数据曾是旧训练语料、影响过以往研究，不能称新测试；仅本阶段新随机模型未在更新中使用这些开发episode。都是Town01 road13，不支持跨道路/地图泛化结论。

嵌套TRAIN为8/32/128/512，左右各N/2。每侧初始4锚点复用上一8帧合法TRAIN选择（teacher center与learner扰动各20%/75%进度）。随后按固定episode顺序轮转，在每个episode内选与已选进度最远的未选点，tie按原行序；不看图像/预测误差选帧。右learner池仅26帧，不能声称driver比例也相同；必须逐层报告teacher/learner和姿态状态组成，样本规模与覆盖/构成变化不能混为单一因果。

冻结全部元数据/CSV、选中原图、初始模型和源码hash。实际网络输入hash为RGB Float32+Float32(speed/8)+one-hot导航，另查纯RGB hash重合；训练最大512与开发96若有相同输入/图像或episode交叉，训练前停止，不偷偷删除开发案例。近似图像不算相同。

训练配方各层一致：原fit_visual_policy!，Adam .0003，batchsize=min(64,N)，seed77002、关闭随机训练增强，原loss=.5×steerMSE+.02×driveMSE。每层最多800实际更新/180秒，总最多3200更新/720秒。每20更新（含0/800）审计完整TRAIN，记录实际batch索引/hash、每样本曝光、梯度/参数更新、误差；到首次审计时TRAIN左右分别达标即停止，不以开发误差停训/选checkpoint。时间上限可在审计点之间终止并记录最终误差。预算没收敛不等于数学不可表达，不追加步数或改配方。

逐侧阈值TRAIN与DEVELOPMENT都预先设为：loss≤1e-4，steer MAE≤.005/max≤.02，drive MAE≤.02/max≤.05，|target steer|>.02无反号。开发只在初始和最终评估，报告不用于选择任何层或延长训练。另按side×source driver以及高偏差状态（|cte|≥.3m或|heading|≥8°）分项，状态真值仅用于采样/评分，绝不提供给网络。

曝光和预算必须明报：相同更新数时小层batch8/32、大层batch64，样本曝光和等效epoch不同；提前停止也改变曝光，不能把结果当作严格隔离的“只改变N”因果实验。输出全量初始/最终train/dev预测与逐步训练指标，全部失败保留。模型均diagnostic_only，保存重载核验；无真实驾驶或独立测试成功声明。


## 实际结果

合同SHA256 `8f77ef5ef8a16e49deb9729cd6b0709378b5daa3584aa84b487db90f59f33d13`；616个输入文件及清单/源码hash在结束后仍匹配。共享初始参数SHA256 `113895a1679610c9df4787c22b1e513143c5ce28f66f44172106403884cda294`，四层初始化参数和初始开发预测CSV逐字节相同。最大TRAIN512与DEVELOPMENT96的episode、实际网络输入hash和RGB hash交叉均0，嵌套和左右均衡核验通过。原始元数据仍为旧TRAIN；本阶段开发仅在内存作为评分角色，没有改旧文件或原正式验证/测试合同。

四层已完成，未追加运行。表中误差为左/右，全部开发都未过逐侧联合阈值。

| TRAIN帧 | 更新 | 实际图像曝光 | 每帧等效曝光 | TRAIN steer MAE | TRAIN drive MAE | DEV steer MAE | TRAIN/DEV联合 |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| 8 | 440 | 3520 | 440 | 0.000101/0.000111 | 0.001506/0.018278 | 0.185802/0.177026 | 通过 / 失败 |
| 32 | 800 | 25600 | 800 | 0.000502/0.000429 | 0.005576/0.023736 | 0.163814/0.182167 | 失败 / 失败 |
| 128 | 800 | 51200 | 400 | 0.013895/0.015914 | 0.042766/0.060177 | 0.092055/0.272692 | 失败 / 失败 |
| 512 | 800 | 51200 | 100 | 0.014348/0.013034 | 0.046032/0.041218 | 0.131780/0.283056 | 失败 / 失败 |

8帧在440更新同时达到两侧全部目标。32帧的**转向**已充分拟合：左右MAE .000502/.000429、max .000826/.001349、反号0；但右drive MAE .023736/max .110060超过.02/.05，因此联合标准失败，不能称32帧转向学不会。128与512在800更新内转向和drive仍未充分拟合。512的训练steer max左.054329/右.068997，反号0；drive max .332688/.422099。

开发误差从最小8帧层就明显高于训练，不是只有大样本才出现。512开发steer MAE左.131780/右.283056、max .353580/.619627、反号7/48与22/48；没有开发达标或驾驶成功结论。开发仅初始和最终评分，没有选择“最好一次”或按开发结果延长训练。

### 恢复与构成分项

512模型开发分项：teacher/learner每侧各24；左teacher MAE .133739、learner .129821，右teacher .101478、learner .464634。高偏差状态左8帧MAE .195622、右29帧.371146，低偏差分别.119012/.148603。分项是固定状态/来源诊断，不是新的恢复episode成功率。

各层teacher/learner样本总数分别4/4、20/12、84/44、400/112。512左右teacher/learner分别170/86、230/26；开发两侧各24/24。右learner训练仅26个而开发占右侧一半，构成差异必须保留。训练左learner目标区间约[.02746,.23994]而开发左learner为[-.38725,-.05669]，状态分布也不同；这支持存在覆盖/分布差异的可检验假设，但不能把目标区间当作图像表示或唯一根因的证明。所有状态真值没有进入策略。

### 预算与可支持结论

总2840/3200更新，131520次实际图像曝光，逐样本ledger重新统计与结果完全一致。8帧提前达标；32/128/512各耗尽800更新上限，无时间封顶。记录拟合循环总约50.53s，不含启动/加载/JIT/初始评分，不是性能提升证据。每帧曝光分别440/800/400/100，训练构成与小层batch大小也不同，不能用曲线作严格“只改变N”的因果结论。

能确认：同一原架构随机初始化可以记忆8帧；32帧的转向可拟合而drive尚未达标；128/512在本预算和固定配方下仍有训练误差；episode隔离开发差距已从8帧层出现。不能据未达标断言数学不可表达、容量不足或唯一优化/覆盖原因。没有更换损失/架构/优化器、搜超参、调图像或补采数据。四个模型均诊断专用，checkpoint重载参数与开发输出4/4精确一致。

## 验证与复现

本地779项回归通过：core511、相关Julia契约/视觉训练199、Python69，包含新8项分层指标/阈值/CLI和2项确定性嵌套/开发分组保护。原生CARLA与保留评估0；全神经E2E594、embedding、diffusion、Julia1.10、远端CI未运行。没有执行/权限阻塞。旧证据和成功模型校验、资源核验均独立保存，结束无任务容器/进程/端口残留。

从仓库根目录，用已有本地依赖，无需CARLA：

```bash
julia --startup-file=no --project=e2e e2e/run_carla_scale.jl --action init --output ../scale-init-new
python3 e2e/carla/freeze_scale.py \
  --teacher-data ../carla-control-evidence/run-v1/teacher-data \
  --dagger-data ../carla-control-evidence/run-v1/dagger-data \
  --anchors ../carla-fit-evidence/run-v1/selection.csv \
  --initial ../scale-init-new/initial-policy.jls --output ../scale-new
julia --startup-file=no --project=e2e e2e/run_carla_scale.jl --action train \
  --teacher-data ../carla-control-evidence/run-v1/teacher-data \
  --dagger-data ../carla-control-evidence/run-v1/dagger-data \
  --checkpoint ../scale-init-new/initial-policy.jls --manifest-dir ../scale-new --output ../scale-new/fits
```

输出必须为新目录，不覆盖旧证据。相邻carla-scale-evidence保存METRICS.json、composition.json、state-coverage.json、contract.json、五份清单、初始权重、输入隔离核验以及每层全部初始/最终预测、逐步审计、batch索引/hash、逐样本exposure和诊断checkpoint。sample-scale.png/.svg是本地科学图，不是新测试或闭环能力证明。模型、数据与图片全部仅本地保存。
