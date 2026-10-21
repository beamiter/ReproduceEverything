# 图像反馈闭环：方案演进记录

当前主路线已按用户选择切换为[CARLA接入](CARLA_INTEGRATION.md)。本轮基线及开始时最新master为`c481e513572b24a908e0a225d5cfa13fe72dcc92`，独立分支`codex/e2e-visual-loop-20261021`。没有额外AGENTS.md或可适用的`.agents/skills`。

原项目`KVGenerator`对已有特征作1×1投影，`VideoPatchEncoder`接patch token；上一阶段几何适配器只训练动作残差，均不能当成raw image-to-action闭环。新增通用`VisualObservation`只含RGB和速度，`VisualDrivingPolicy`训练3层CNN及动作头；真实CARLA用官方Python API和独立stdio sidecar，不依赖自建渲染环境。

初查未发现CARLA/MetaDrive/其他现成驾驶模拟器；系统中的ROS和Unity机器人SDK不是可验证的离线驾驶环境，未启动或改动。曾构建轻量针孔道路像素原型验证CNN梯度及图像干预。用户选择CARLA后，原型入口已移出仓库交付主体，只保留`e2e/carla/testsupport/road_fixture.jl`作为通用视觉单元测试。其训练/消融实验和旧checkpoint仅保存在任务外部archive中，不计CARLA成绩。

GPU最初在受限执行环境查询失败，后经授权只读宿主检查确认RTX4090D、24GiB及Vulkan正常；不能归因为驱动损坏。未修改驱动、网络、权限或系统应用。CARLA0.9.16官方wheel已安装到任务目录，真实服务器RPC超时；官方服务器包HEAD返回403，未开始大下载，具体阻塞见CARLA文档。

当前明确未完成：真实CARLA相机数据、CARLA数据训练、真实仿真闭环成功率、录像及场景级benchmark。mock传输与轻量渲染检查只证明接口和神经内核；不能替代这些验收。
