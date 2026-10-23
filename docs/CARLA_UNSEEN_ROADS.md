# 冻结权重的训练未见道路评估

先保留3abd0f4的12/12checkpoint、源代码和所有证据。本阶段在独立工作树进行，
不改变旧manifest覆盖的基线文件。审计谱系确认seed77001随机初始化无预训练权重，
matched新源及后续中心学习只行驶Town01road13与出口3/15。

事前固定road14双向曲线和road12双向直道，整个参考路线含7/8/12/14，均与训练
物理道路无交叉。road14曾见于旧研究开发/验证资料，因此是权重训练未见道路，
不是研究者从未接触的盲选地图。远处图像背景也不保证从未出现在训练像素中。
保留每条曲线的角度、长度、曲率和出口；外观与曲率并非严格单变量控制。

最多4次teacher质量reset，每条<=32prep+200main；必须全4实测就绪、整车合法、
严格目标成功且无碰撞压线，否则不释放模型测试。教师数据split=diagnostic，训练
读取器禁止将其作TRAIN。仅在质量门槛通过后，冻结原模型实际控车8次，每条件2次，
种子1102101–1102108、顺序1102000，保持天气321012、正式相机/物理、低速空交通。
严格评分目标、姿态、碰撞、lane、超时、恢复、动作稳定性和原生反馈；每例都保留。
无训练、无新模型选择、不使用旧12/12测试调参，不因失败追加reset或放宽标准。

若失败，只诊断。未来TRAIN候选road20/22及出口5/15，未来评估候选road11/19及
出口0/8；与本次评估7/8/12/14分别登记，当前评估帧不能移入训练再声称泛化。
既有历史研究暴露仍须披露，未来协议另行冻结，不在本阶段执行。

故障安全边界：Python相机缺失、仅陈旧队列、未来帧/世界对齐故障或无效控制时
请求转向0、油门0、全刹车，锁存故障直到RESET；Julia缺失输入或陈旧响应亦请求
EMERGENCY_STOP并锁存，健康通道确认STOPPED仅代表命令提交。RPC拒绝、断开或
超时不能假称已刹住车。单元测试使用显式fake actor/stdiopeer，不是物理停车验收。

原证据约959MB计入预算，另预留10MiB新工作树；新增证据/当前容器/20MiB日志余量
共同<=2GiB，空闲>=15GiB（启动>=40GiB）。只用现有CARLA镜像、本任务loopback端口，
退出清理actor/container/settings/weather。不推送、不上传、不改全局依赖/安全或收费。

执行记录：run-v1在预检停止，实际reset0；Julia故障测试预期ArgumentError，实际
异步封装为TaskFailedException，修正精确异常类型后新run-v2保持同场景/种子/预算。
同时把祖先128帧清单中learner与teacher来源全部核对，保守道路仍3/13/15。
Python138和Julia46focused通过。run-v2教师4/4严格目标、0碰撞压线，625源观察、
835原生捕获、98准备tick；完整BGRA解码/哈希、姿态与相机外参、相机/物理属性、
源帧标签/速度/前次转向/实际提交链均通过附加核验。教师容器和actor已释放。
该数据split=diagnostic而非TRAIN，没有模型前向或学习；核验后才释放下述冻结策略8次。

## 实际冻结策略结果

8次全部就绪但0/8成功：左弯0/2、右弯0/2、直道0/4；7次压线、1次超时，碰撞0。
直道两例路线进度达到100%仍失败：首次进入目标进度窗口时分别横向误差-.641m
或航向误差-.160rad，超过既定目标要求，不能以累计进度替代到达成功。其余曲线
25/29步即压线，左右平均路线完成约36.22%/29.81%；直道均值83.80%。

725次策略调用/实际控制、1145次原生捕获、196准备tick。全部实际输入/控制/新帧
链通过审计，725输入离线重放最大差1.49012e-7，权重哈希未变。教师与策略在各自
准备结束时的速度/进度/横向/航向/z/pitch/roll记录差均为0，不等于像素相同。
这否定本轮条件下的跨道路可靠通过；不否定旧同路12/12的原始范围。

只做离线诊断：既有teacher_reference在625个真实teacher源状态上重建raw动作
最大差0，随后对725个learner状态计算反事实目标（仅分析，不输入模型，不执行）。
连续3帧转向偏差>.05的首点，左弯均第1步、右弯第2/3步，直道第8/11/16/31步；
之后出现姿态误差累积。没有新模型前向/梯度/训练/原生reset。这支持未见道路上
映射偏差已经在近中心状态出现，但外观、曲率、场景背景等仍混杂，不指定唯一根因。
全部失败和8段实际正常模式视频仅本地，不能挑走失败再报成功率。

Python141项、相关Julia305项通过（包含新缺失/陈旧输入12断言）；完整神经E2E、
其他Julia版本及远端CI未跑。失败单测的首版与未执行冻结稿仍保留，未改变场景/种子。
本轮到诊断为止，无新TRAIN、无采集追加、无模型优化/替换。未来道路候选只是草案，
并未执行，且当前评测像素/道路不得转作TRAIN后重新称泛化。

```sh
python3 e2e/carla/unseen_road_experiment.py --action freeze --output /new/empty/unseen-study --base .. --client ../carla-client
python3 e2e/carla/unseen_road_experiment.py --action teacher-run --output /new/empty/unseen-study
python3 e2e/carla/unseen_teacher_certificate.py --root /new/empty/unseen-study/teacher
# 只有teacher门槛通过才会接受以下释放：
python3 e2e/carla/unseen_road_experiment.py --action policy-freeze --output /new/empty/unseen-study
JULIA_DEPOT_PATH=/tmp/juliafun-depot:$HOME/.julia python3 e2e/carla/unseen_road_experiment.py --action policy-run --output /new/empty/unseen-study
```
