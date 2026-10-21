# 单道路图像闭环恢复：合同与进度

基线c80f3e3d01e1634c1ca40dad8f2753e287fb5eac，独立分支codex/carla-single-road-recovery-20261021，启动时工作树干净，无任务容器。旧strict-v3数据、checkpoint、保留测试和报告不改写。本批只本地提交，全部视频只本地保存。

先做固定种子直接控制/同步batch命令的正负转向脉冲对照，记录source/target frame、命令、缓存readback、同frame snapshot航向/速度和实际RGB；再验证teacher恢复、转向符号及镜像标签代数。镜像并不保证真实RHT道路像素分布等价，第一轮不使用镜像增强。时序问题须先诊断再采集，不能把缓存值当动作标签。

单道路Town01 road0 lane-1，沿既有straight路线截取36m，目标30m；不含路口、不作跨道路泛化声明。官方0.9.16固定镜像、Epic，RGB64×40、FOV90，dt.05，最大600步；低速目标3m/s，空世界/固定绿灯。RGB/ground speed/straight导航是全部策略输入，真值仅环境/teacher/评分。

训练初始条件：中心、横偏±.25/±.5m、航向±2/±4°、±.5m与±3°同向/反向组合，seed100000段；验证中心、±.45m、±3°、±.45m与±2.5°外偏，seed110000段；新保留集中心、±.6m、±3.5°、±.6m与±3°同向/反向，seed120000段。episode与seed分离，图像来自同一道路，不能称地理泛化。合同/场景JSON及SHA在训练前冻结。

成功要求沿指定路线至少28m、目标距离≤2.5m、目标横偏≤.3m且航向≤3°、无碰撞/走廊越界。恢复时间为首次进入|横偏|≤.15m且|航向|≤2°并保持10tick；扰动任务还必须达到恢复。走廊>1.1m、航向>20°、倒退/投影跳跃、碰撞失败；静止超时。报告逐例最大/RMS/末端误差、进度、恢复时间、碰撞、越界、超时、请求及实际已限幅动作变化率/jerk、NN延迟。

预算：最多两次训练，每次≤24epoch，总实际训练帧≤6000；第一轮13条teacher恢复episode，平衡正/负/近零转向标签，避免中心线尾段淹没恢复样本。必要时仅一轮训练场景DAgger（最多8×100帧），模型不读取teacher，oracle建议只作事后训练标签，不冒充实际执行动作。验证7/7成功且6个扰动均恢复后，冻结checkpoint/config再一次运行9case×6模式保留测试（正常/黑屏/冻结/空间打乱/速度-only/固定）。若两次预算后仍未稳定，报告失败并保持新保留集未运行，不无限调参。验收需要正常视觉在扰动恢复上优于消融和基线；loss或输出敏感性不替代成功。

证据相邻carla-recovery-evidence，完成后补实际诊断、数据、结果、命令、SHA与资源清理。资源使用沿用本任务容器/loopback端口，不下载、不上传、不改驱动或系统设置，至少保留40GiB磁盘余量。


## 已确认诊断

实测direct与同步batch各两条90step正负转向脉冲：direct缓存readback错位8/9帧，batch为0；两种传输物理航向终值差<.003°，首个target反馈帧已有方向正确的yaw响应（一次.05s转换，不是零物理延迟）。因此未发现全局转向反号或多帧控制滞后导致旧失败的证据。使用官方[apply_batch_sync](https://carla.readthedocs.io/en/0.9.16/python_api/#carla.Client)且due_tick_cue=False，再显式tick一次；避免双tick和未确认命令。

teacher的13个训练/7个验证恢复全部成功；五组左右初始扰动首个teacher控制符号正确、转向镜像和最大约2.3e-5。镜像/限幅代数测试通过，但实际背景并不保证镜像等价，禁用增强；没有把禁用镜像的单独收益当作已完成因果消融。

首轮13episode共2834实际RGB，标签bins为负310/近零2221/正303。只用训练标签平衡成2832采样（每bin944，有放回；不冒充新采集帧），24epoch无镜像、Adam lr=.001，CNN gradient .0630264、权重L2变化.318629，loss .0032859→.000125532。验证7/7通过且恢复，因此不启动第二轮/DAgger，随后冻结checkpoint。主要证据排除了明显符号错误，恢复数据覆盖/分布改造与小范围视觉反馈共同产生结果，不能单独归因某一个因素。

冻结评估合同SHA256：774d239d000426d84e03582542dc42ec704da770add55f4955066c8ca0e6e5d7；冻结checkpoint SHA256：b45d6ab6f0b2fb7dc0fc75781d1bb5626d1fd864bec50f0c3a81e7d8576d7dca。实验时41个源文件已按合同SHA校验并归档在相邻run-v1/environment/source，环境Project/Manifest一并保存。未修改旧strict-v3结果。

复现（已有镜像/wheel/GPU运行时及Julia环境）：

```sh
python3 e2e/carla/recovery_experiment.py --client-path ../carla-client --road-catalog e2e/carla/scenarios/recovery-road.json --output ../carla-recovery-evidence/reproduce
```

Julia不在PATH时加`--julia /absolute/path/to/julia`。bundled road-catalog来自实际CARLA waypoint trace，与冻结实验的19个路点逐项相等，只供环境/teacher/评估，不进入策略；不使用旧训练图像或测试结果调参；只取Town01 road0、目标30m，绝非再次运行strict-v3测试。所有新输出目录必须为空。


## 完整保留评测结果

冻结后54/54执行，一次测试，无测试后调参：

| 模式 | 成功 | 恢复过（含中心） | 平均每例横偏RMS(m) | 终止 |
|---|---:|---:|---:|---|
| 正常RGB CNN | 9/9 | 9/9 | .2033 | 9目标成功 |
| 黑屏 | 0/9 | 2/9 | .5679 | 9走廊/航向失败 |
| 冻结首帧 | 0/9 | 1/9 | .4972 | 9走廊/航向失败 |
| 空间打乱 | 0/9 | 2/9 | .5281 | 9走廊/航向失败 |
| 速度-only、steer=0 | 1/9 | 1/9 | .5678 | 1成功/7失败/1超时 |
| 固定steer=0、throttle=.2 | 0/9 | 1/9 | .6131 | 8失败/1超时 |

正常视觉的8个扰动全部恢复，恢复时间1.05–5.8s、中位4.325s（中心.05s单独计，不混入扰动时间统计），最终横偏平均绝对值.06484m、最大.19039m，最终航向误差最大.6793°，无碰撞/无lane-invasion/无超时。恢复是首次连续10tick进入.15m/2°带，不保证此后始终留在该带；最坏最终.1904m仍在目标.3m容差内。RMS含初始扰动且按各例终止前轨迹统计，不同终止长度使其只适合作描述；成功与恢复的配对结果是主要验收依据。

所有模式接触碰撞0，提前走廊/航向终止限制了暴露；不能外推安全能力。黑屏/冻结/打乱有少量短暂恢复过，但未到达安全目标，绝不计成功。路线进度即使被clip到100%也不能替代目标/恢复约束。空间打乱保留RGB颜色集合但改变位置，所有干预均真实进入CNN，未还原。54段H264解码帧数均与steps相符，9692张PPM重读Float32后SHA与模型输入逐帧一致。

正常9例NN函数推理median范围.1584–.2169ms、p95范围.2752–1.2228ms，不含渲染、IPC、磁盘和执行器，未宣称加速/实时保证。已确认提交控制的最大转向变化率约1.5/s，平均每例RMS变化率.1849/s；shuffle为1.1860/s。日志同时记录请求/限幅后提交值，后者经batch response确认；不是轮胎角度或实车舒适度遥测。

离线E2E594/594、recovery16/16、core481/481、Python35/35通过；CI增加独立recovery合同检查，未实际触发云CI（既有账号账单阻塞未改）。真实新batch后端失效检查3/3：NaN控制、缺失camera、推理禁止训练rollout；拒绝控制不tick，全部actor清零、异步设置恢复。7个本阶段记录容器CID均不存在，无任务进程、25200/25201无监听；GPU空闲22234MiB、盘余69665460224bytes。没有修改其他作业。

交付证据位于相邻carla-recovery-evidence：METRICS.json、test-cases.csv、label-audit.json、DIAGNOSTIC_SUMMARY.json、video-validation.json、live-failures.json、final-resources.json。checkpoint为run-v1/model-1/policy.jls，SHA在上文，环境及41份冻结源快照可复现。测试后只增加CLI缺参/未知参数拒绝、打包与实验路点相等的几何配置及测试，不改模型、控制、评分与checkpoint；准确实验源仍在environment/source。

旧strict-v3的15个交付artifact均按原SHA核验不变。旧跨道路0/4与新单道路9/9不是同一任务，不能直接宣称跨道路升级；新阶段收益来自同一冻结合同下正常视觉9/9 vs各消融0/9/基线1/9或0/9。仅单道路、9个保留初始条件和种子、低分辨率单帧CNN/晴天无NPC，仍未验证其他道路、弯道、动态交通、红绿灯/停车和多次独立随机试验；不称FSD复刻。DAgger分支实现了训练专用标签/rollout隔离及单元检查，但本轮没有执行它，不能称已做真实DAgger训练。全部新视频仅本地保存，未上传；代码只本地提交。
