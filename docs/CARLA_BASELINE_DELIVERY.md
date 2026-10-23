# 可复现的 CARLA 视觉闭环基线

默认模型是原已见道路12/12基线，绝不自动选择最近训练的候选。其本地路径为任务目录下
`carla-ready-evidence/center-learning-v2/fits/fresh/diagnostic-policy.jls`，SHA256为
`00727d52ee032069dbddca0a395981e766776b732387dc08cfc8059fa87a2113`。
权重、数据、原始帧和视频不随代码发布；仅clone仓库并不能得到这些文件。缺模型或hash不符会在反序列化/启动CARLA前停止；可用`--checkpoint`指定同hash的可信副本，不能用失败候选冒充默认策略。

在当前仓库运行一条命令（输出目录必须全新）：

```bash
python3 e2e/carla/baseline.py --output ../my-baseline-demo
```

默认运行原DEV左右起点各1次并在`local-videos/`生成全部两段可查看本地MP4（含失败，不上传；需要已安装ffmpeg/ffprobe）：真实相机RGB→Julia完整CNN（加实测速率、导航2）→受限控制→CARLA执行器→新相机反馈。主窗口无teacher动作/地图真值输入，不播放录像。教师及人工reanchor只用于启动准备，不能称自主启动。默认64×40前视、.05s同步、约3m/s、已见Town01road13、无交通/固定绿灯；不是FSD、跨路、天气泛化或实车能力。

可先只做环境检查：

```bash
python3 e2e/carla/baseline.py --action preflight --output ../my-preflight
python3 e2e/carla/baseline.py --action regression --output ../my-compatibility
python3 e2e/carla/baseline.py --action evaluate --output ../my-historical-evaluation
```

`regression`预登记重跑原测试a/c左右各1次（共4），`evaluate`是原12次正常条件的历史回归；复用旧条件，不是新的保留测试。配置/顺序/种子来自`baseline_config.json`。本交付实际验证范围以结果报告为准，不把提供12次入口等同本轮重新跑完12次或72次消融。

预检仅使用已安装的官方CARLA0.9.16固定digest镜像、现有task-local Python3.10wheel、Julia1.12.6/Flux0.16.10和可信checkpoint；不下载、安装、改权限、驱动、网络或Docker设置。E2E版本化Manifest锁定已验证环境。默认资源路径为仓库旁`carla-client`及本地Julia；可用`--base`、`--client-path`、`--julia`指定现有路径。Julia/Flux或模型hash不符会明确失败，不能静默迁移序列化权重。预检黑屏前向只是数值加载检查，不算驾驶测试。

本任务容器固定loopback25200/25201，冲突时拒绝接管；CPU8、内存24GiB、shm2GiB、GPU0，启动前要求两个文件系统40GiB余量、GPU空闲显存8GiB。每轮数据/容器可写层/日志预算512MiB，余量最低15GiB；每次最多32准备tick+200主步。超时/异常/Ctrl-C均清理拥有的子进程、actor及容器，保留日志，不删除其他数据或prune镜像。失败不自动重试，不接管现有CARLA实例。

默认运行使用当前仓库sidecar/解析器，不再沿用旧绝对路径。完整14字段天气取自原成功基线实测值，逐帧读回核验。急刹通过batch提交绕过CARLA sticky客户端缓存，输入丢失/陈旧/非法控制及恢复元数据错误锁存，需显式RESET恢复。全刹请求不是物理停车证明；既有4/4停车证据仅适用于约2.81–2.83m/s、Town01road22直道、指定物理/天气，不能推广到当前弯道、高速或任意故障。

输出保留预检、checkpoint/参数/源码/环境hash、冻结catalog/顺序/规则、逐帧原始BGRA/RGB、实际网络输入和动作账本、原生/重放核验、逐例成功/失败和清理。当前回归heldout=0，历史首次测试的heldout=1及元数据纠正另存，不覆盖旧结果。

完整本地回归：

```bash
python3 scripts/check_all.py --julia /path/to/existing/julia --output ../full-regression
```

覆盖core、七个模块、隔离bicycle求解器数值测试、完整E2E+全部CARLA单元契约、Python、非交互core示例和notebook索引。无模拟器/真实数据参与单元测试；依赖缺失/测试失败均保留并继续其他独立套件，不能把未执行计通过。仅现有Julia1.12.6和本地测试有结果；远端CI未触发，其他Julia版本未验证。历史诊断实验和候选保留独立脚本/文档，均非默认模型。

`bicycle/Project.toml`隔离求解器测试，避免为了数值回归解析整个根绘图/调试环境；原求解器版本保持，数值工具使用兼容范围。其精确解析清单另存版本化Manifest，当前依赖仅在本任务/tmp隔离depot中获取；全局环境未改。`examples/bicycle_demo.jl`是交互绘图应用，明确排除在无界面回归外，其数值模块由bicycle完整测试覆盖。

旧RobotDynamics0.4.8会覆盖LAPACK方法，不能在Julia1.12生成普通预编译缓存。隔离bicycle测试沿用旧示例的`--compiled-modules=existing`模式；数值230项通过，未修改第三方库。该限制不涉及默认CARLA环境，后续升级求解器需另做兼容验证。
