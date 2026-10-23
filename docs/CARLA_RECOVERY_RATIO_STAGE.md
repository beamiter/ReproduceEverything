# 固定唯一图像池的恢复采样比例对照

本地基线bbb15c7803a92848f04ce0b66dcfd97ecd40fb44，已通过GitHub接口发布为57a4c0bbcc022b2df9759ab8a77f1157ccbc4ec3，二者树均92939d48d5b284eb77b134bc5955879f0fd7f5a7。本轮独立分支codex/carla-recovery-ratio-20261022，仅本地提交，不再次推送/上传。没有CARLA或保留集，不替换9/9成功模型。

## 运行前协议

旧TRAIN的learner恢复数据每侧只有1条rollout：移动帧左86/右26。这是唯一图像数，**不是86/26独立恢复事件**。恢复样本在此指learner状态上的teacher纠正标签，不是成功恢复轨迹。继续用scale阶段同6个TRAIN episode，开发沿用同4个隔离episode的96帧，逐字节复用，均是旧研究数据而非新测试。

为避免把相邻帧包装成独立数据，固定128张唯一图像池：每侧teacher56（2个episode各28），learner8（1个episode8）。各episode内按原时间行序等距选，source frame至少相隔3帧；但thinning不使同rollout图像独立。左右64/64，两臂唯一图像、episode、标签和初始模型完全相同；共同缩小总量，不与上一512帧绝对结果作单变量比较。

只改变采样权重。每epoch128个曝光槽，两侧各64：control每侧teacher56/learner8（12.5%）；recovery3x每侧teacher40/learner24（37.5%）。恢复8图像在treatment每epoch各出现3次；teacher56图像按固定循环取40，跨epoch轮转，未删除其唯一图像资格。control就是原数据池的uniform permutation。两臂共享每epoch同一randperm槽位排列及随机流；图像实际索引差异就是预定采样干预。

原fit_visual_policy!只增加可选epoch_order钩子，默认不变，验证索引合法且长度与曝光槽数一致，允许重复。原架构/loss/Adam .0003/原始像素/速度/导航不变，batch64，seed77002，关闭随机增强。共享scale阶段seed77001未训练初始snapshot（参数hash113895a1679610c9df4787c22b1e513143c5ce28f66f44172106403884cda294），每臂新Adam状态。

两臂均固定400epoch=800更新=51200图像曝光，各最多180秒；无训练/开发提前达标停止或最佳checkpoint选择，只有非有限数/时间限制终止。若未同时完成800更新，不作完整匹配收益结论，不补跑。每20更新记录未加权唯一TRAIN池误差及实际batch梯度，另存实际采样epoch损失、源索引/图像hash、槽位排列hash和逐图曝光。重复采样不是增加独立图像/episode。

严格能力指示保持每侧：loss≤1e-4，steer MAE≤.005/max≤.02，drive MAE≤.02/max≤.05，有效反号0。条件性配比收益门槛：treatment开发learner左右steer MAE分别比control下降至少10%，两侧开发总体MAE均不恶化超过5%，两侧反号数不增加，且更新/总曝光/初始权重完全匹配。即使达到该相对门槛也不等于严格能力、泛化或驾驶成功。开发只初始/最终评分，不用于改比例、种子、预算或选checkpoint。

报告teacher/learner、高偏差状态（|cte|≥.3m或|heading|≥8°）及左右分项。真值只用于选择/评分，不能进入模型。输入/图像/episode泄漏检查与源hash冻结在训练前。只有单种子/每侧一条恢复TRAIN rollout，结论限于固定数据和种子的采样权重干预，不能唯一解释以往失败或推广到新独立恢复事件。没有超参搜索或新采集。

## 实际执行与曝光核验

两臂各运行一次，均完成800更新、400epoch和51200次图像曝光，没有达到180秒限制，也没有根据开发结果延长或挑选checkpoint。相同初始参数、初始开发输出和全部400个槽位排列hash逐项一致。固定池包含112张teacher图像和16张learner图像，仍只有左右各1个learner rollout。开发96帧与上一阶段CSV逐字节一致，episode、完整策略输入hash及RGB hash与TRAIN交叉均为0。此前已用于研究的开发数据不具有新保留测试资格。

| 每臂实际曝光 | 左teacher | 左learner | 右teacher | 右learner | 合计 |
|---|---:|---:|---:|---:|---:|
| control 12.5% | 22400 | 3200 | 22400 | 3200 | 51200 |
| recovery3x 37.5% | 16000 | 9600 | 16000 | 9600 | 51200 |

control每张唯一图像曝光400次；recovery3x每张learner图像曝光1200次，每张teacher图像285或286次。两个保存的诊断checkpoint均通过参数与开发输出重载一致性检查。循环计时分别26.17秒和16.85秒，合计43.02秒，不包括进程启动、数据加载、初始评分和部分编译开销；先后执行存在编译差异，不能据此宣称性能提升。

`scale_fit`的曝光账本改为逐索引累加，以正确记录同一batch中的重复样本；原不重复采样结果不变。可选采样钩子的control与原默认trainer在同一合成fixture上四次更新后参数hash完全相同。没有改变模型、原损失、优化器或推理输入。

## 实测结果：收益门槛未通过

下表为最终checkpoint在唯一TRAIN池和隔离开发集上的转向MAE。TRAIN采用每张唯一图像等权评分，不能与有重复权重的训练目标混用；开发每侧teacher/learner各24帧。

| 数据与分项 | control 左 | recovery3x 左 | control 右 | recovery3x 右 |
|---|---:|---:|---:|---:|
| TRAIN总体 | .004571 | .004200 | .008569 | .008953 |
| TRAIN teacher | .004602 | .004442 | .007693 | .009425 |
| TRAIN learner | .004354 | .002504 | .014696 | .005647 |
| 开发总体 | .100177 | .090558 | .318144 | .293944 |
| 开发teacher | .090693 | .131851 | .118906 | .100379 |
| 开发learner | .109661 | .049265 | .517382 | .487508 |
| 开发高偏差状态 | .178604 | .089019 | .400370 | .377219 |
| 开发反号数/48 | 0/48 | 6/48 | 23/48 | 22/48 |

learner开发误差的treatment/control比为左.44925、右.94226。左侧下降55.1%，右侧只下降5.8%，未达到两侧分别至少10%的事前门槛；左侧新增6例反号，均在teacher开发分项，也违反反号不增加条件。虽然两侧总体MAE均下降，**预注册配比收益验收仍失败**，两臂严格TRAIN和严格开发能力门槛也均失败。TRAIN最大转向误差control左/右=.01365/.03688，treatment=.01156/.03815；drive MAE分别左/右=.04562/.04806与.04659/.04500，同样不能只挑转向均值宣布拟合完成。

将最终TRAIN逐图误差按真实曝光次数加权后，steer MAE为control .006570、treatment .005863，drive MAE为.046844/.056218，原联合loss为.00018767/.00019123。这是最终模型的加权评分；逐epoch训练损失在不断变化的参数上计算，两者不是同一统计量。模型确实更新、恢复样本拟合改善，但teacher分项与反号结果显示干扰，不能将恢复权重不足确定为唯一根因。

本轮仅支持固定图像池、单初始化和相关rollout下的权重干预结论。不支持驾驶提升、跨道路泛化、独立恢复数据增加或数学容量限制；未运行CARLA、任何保留集或新闭环，也未替换成功单道路9/9模型。预算到此结束，不追加训练。

## 复现与证据

原始数据和checkpoint仅本地保存，不随仓库发布。以下命令从仓库根运行；输出目录必须全新，固定清单生成后应检查`contract.json`、`pool.csv`和`development.csv`的hash，再启动两臂。运行依赖现有Julia E2E环境与NumPy，不能仅凭克隆仓库获得本地采集数据。

```bash
python3 e2e/carla/freeze_ratio.py \
  --teacher-data ../carla-control-evidence/run-v1/teacher-data \
  --dagger-data ../carla-control-evidence/run-v1/dagger-data \
  --scale-manifest ../carla-scale-evidence/run-v1 \
  --initial ../carla-scale-evidence/initialization/initial-policy.jls \
  --output ../ratio-new
julia --startup-file=no --project=e2e e2e/run_carla_ratio.jl \
  --teacher-data ../carla-control-evidence/run-v1/teacher-data \
  --dagger-data ../carla-control-evidence/run-v1/dagger-data \
  --checkpoint ../carla-scale-evidence/initialization/initial-policy.jls \
  --manifest-dir ../ratio-new --output ../ratio-new/fits
julia --startup-file=no --project=e2e e2e/test_carla_ratio.jl
python3 -m unittest discover -s e2e/carla -p test_ratio_data.py
```

本地`../carla-ratio-evidence/`包含冻结合同及训练前源码快照、逐batch实际索引、逐图曝光、400次采样排列hash、逐侧/逐状态预测CSV、训练曲线、两个诊断checkpoint、`METRICS.json`和图表。训练前补全共享helper的源码hash记录保存在`pre_execution_provenance_update.json`，原合同也保留；未改变数据、预算或门槛。仓库仅保存代码、测试与本报告，所有采集数据、图像、视频和模型继续本地保存。

最终本地回归1330项通过：core513、完整E2E594、其余Julia合同153、Python70；预检重复运行不重复计数。两个实际诊断checkpoint重载检查单列，不计入1330。此前13阶段共33324个受保护文件与本轮232个冻结输入hash均核验不变。没有启动本任务CARLA容器，结束时任务进程及25200/25201监听为空。未运行Julia1.10、embedding、diffusion或远端CI；本轮尚未推送。
