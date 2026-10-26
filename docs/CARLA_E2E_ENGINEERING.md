# 三轮实验的工程收尾与可靠状态

本批以`99531b613f6c21e2eaecf209988d0c82af94864c`为父提交，只有状态/复现交付工程，不新增模型、训练、数据采集或CARLA运行。生产策略、默认baseline配置和成功模型保持。

## 三个研究提交及真实结论

|本地提交|原工作树|结论|
|---|---|---|
|`0edd9c29fd41df1f495d912ccf0e85e3bd7de991`|`juliafun-reflection`|同预算镜像投影候选DEV左右MAE .2146/.1755，左20/20明显反号，失败|
|`1cd1914e1d54d216aa6dd12c6b19e015cbebe762`|`juliafun-reflection-audit`|独立镜像/符号/上下文/损失重放未发现生产契约错误；镜像项覆盖原项，公共模态使支路分解非唯一|
|`99531b613f6c21e2eaecf209988d0c82af94864c`|`juliafun-branch-supervision`|单支监督压低TRAIN支路误差，却未过最终DEV门槛：左右MAE .2327/.1580，左仍20/20反号|

40个DEV帧只有4episode，且被反复使用，有选择偏差。三个提交不等于驾驶能力升级；没有新CARLA控车、独立保留TEST或成功模型替换。旧9/9、12/12和跨路0/8、多路1/8均保持历史身份。

数值实验的原入口与源码合同保留在原工作树及相邻证据`source/`中。依赖已有合法本地数据/权重、Julia1.12.6/离线环境；输出必须全新，不能对旧证据执行重做：

```bash
# 在对应原工作树运行。这里仅列复现入口，本工程批次没有再次执行它们。
python3 e2e/carla/reflection_experiment.py --action freeze --base .. --output /new/reflection
python3 e2e/carla/reflection_experiment.py --action run --output /new/reflection

python3 e2e/carla/reflection_contract_audit.py --base .. --output /new/audit
julia --project=e2e e2e/run_carla_reflection_audit.jl /new/audit
julia --project=e2e e2e/check_carla_reflection_loss.jl /new/audit
python3 e2e/carla/analyze_reflection_contract.py --run /new/audit

python3 e2e/carla/branch_supervision_experiment.py --action freeze --base .. --output /new/supervision
python3 e2e/carla/branch_supervision_experiment.py --action run --output /new/supervision
```

详细协议/预算分别见CARLA_REFLECTION.md、CARLA_REFLECTION_CONTRACT_AUDIT.md、CARLA_BRANCH_SUPERVISION.md及各RESULTS文档。原始脚本逐文件hash校验不被放宽，不因工程更新重写旧合同。

## 已确认的状态缺陷与修复

旧`CARLA_REFLECTION_PROGRESS.json`完成后仍带基础提交`current_sha=2707d7e...`，虽然`commit_sha=0edd9c2...`正确。实验程序的执行/终态状态依赖外部手动收尾，验证失败、Popen失败或进程成功后分析失败没有共同终态保护；普通write_text也可能留下截断JSON。

新`e2e/carla/experiment_status.py`提供统一外层监督，原实验代码/输入保持不变：

- 同目录临时文件、flush/fsync、os.replace及目录fsync，保证单个JSON文件原子替换；拒绝NaN和不完整序列化。
- `run-status.json`是权威状态，progress/result镜像带同一run_id/revision。多个文件并非一个文件系统事务，镜像中断时读取权威文件，再显式修复镜像。
- 正常完成、门槛失败、异常、中断、子进程/分析失败均落终态，清除running并记录finished_at/失败阶段；门槛失败表示流程完成，不表示驾驶通过。
- 锁和既有输出检查拒绝重复执行，不自动重试失败训练。子进程异常/超时仅清理本监督器创建的子进程。
- `source_sha`保留执行代码来源；`current_sha`跟随最终`commit_sha`。工作树未提交时不假装有交付SHA；本地提交且干净后通过finalize同步两个别名。
- 旧完成状态仅在两文件已证明终态、commit_sha一致时修正元数据，原文先备份，指标和基础提交不改。活动/冲突状态拒绝自动改写。

未来应从本工程工作树使用监督入口，明确指定**原实验工作树**为repo，避免把新监督代码混进旧数值合同：

```bash
python3 e2e/carla/experiment_status.py \
  --root /new/supervision --repo /absolute/juliafun-branch-supervision \
  --progress-path /task/CURRENT_PROGRESS.json --result-path /task/CURRENT_RESULT.json \
  --analysis-name offline-analysis.json --max-seconds 650 -- \
  python3 e2e/carla/branch_supervision_experiment.py --action run --output /new/supervision

# 读取权威状态；以下均不重启实验。
python3 e2e/carla/experiment_status.py --root /new/supervision --repo /absolute/juliafun-branch-supervision
python3 e2e/carla/experiment_status.py --root /new/supervision --repo /absolute/juliafun-branch-supervision --repair-mirrors
python3 e2e/carla/experiment_status.py --root /new/supervision --repo /absolute/clean-delivery-worktree --finalize-commit
```

内层预算/源码检查仍生效，外层650秒不增加180秒优化预算或800更新上限。SIGKILL/断电不能保证finally执行；此时权威文件最后心跳可能陈旧，不能把它当进程仍活跃或自动重启许可。单独诊断步骤可分别用新状态目录监督，不能用审计终态冒充训练/驾驶通过。

## 最终验证与默认能力

最终代码运行完整`e2e/full_tests.jl`，包括原神经网络、离线策略和所有自动发现的CARLA契约；计数在根工程交付报告中，与定向状态测试分列。测试中小型确定性fixture不计新研究训练，完整回归不启动CARLA。

默认入口仍为`python3 e2e/carla/baseline.py --output /new/baseline-demo`；其固定成功12/12模型文件hash `00727d52ee032069dbddca0a395981e766776b732387dc08cfc8059fa87a2113`、配置/源码和原9/9权重均保持。该命令会启动既有CARLA，本工程批次仅核对默认配置/模型和离线回归，**没有再次运行演示**。失败实验模型只在显式实验入口中使用，不成为默认策略。

下一步应围绕数据/视觉几何表征覆盖制定新诊断：先区分可见车道几何能否跨路预测与动作映射是否转移，再决定监督或数据改造。GT只作合法TRAIN标签/评估；冻结新开发/未来测试划分，不把本批反复使用的DEV改称盲测。这里只给建议，没有新增采集或实验。

所有旧证据与视频/模型/数据保留本地。无推送、上传、计费/安全配置修改；状态修复前后差异、完整回归日志、模型/工作树保护及最终本地SHA见相邻`carla-e2e-engineering-evidence`及根CARLA_E2E_ENGINEERING交付文件。
