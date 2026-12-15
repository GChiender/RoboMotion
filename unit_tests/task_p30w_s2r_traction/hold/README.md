# P30W 持续停稳与定位否决

仿真唯一输出目录为“视觉/持续停稳01”。打开持续停稳复核.md 读取结果和按顺序执行的命令。恢复时保留相邻前置归档，所有入口只执行本地仿真、LangGraph 规则与内存账本，无机器人或云传输。

- plan.md、push.md、beacon.md、guard.md 顺序冻结，后续假设沿用前面产生的失败。原始错误不删除。
- red.log → green.log，停稳证据与看门狗。protocol.log 暴露真实 LangGraph 在第一个观测时入队，第二个观测才接受。修正测试夹具后 protocol2.log。run.log 为首次启动参数格式错误，preflight_plan.json 是当时输入散列，将净空端点转为普通列表后用 run2.log。audit.log 为压力组配对顺序错误，按场次、地形、增益和策略排序后用 audit2.log。
- audit_red.log → audit_green.log、push_red.log → push_green.log、anchor_red.log → anchor_green.log、guard_red.log → guard_green.log、review_red.log → review_green.log 验证独立真值、物理脉冲、锚点、末速判据和统计分母。其余日志记录对应模块实跑。模型、代码、版本及相对输入散列见归档总恢复清单.json，最终测试状态见 tests.json。
- 当前未测项包括实机、跨场独立定位精度、强噪声、视觉漏检、长时运行和设备急停。物理仿真和真实 LangGraph 沙盒的测试范围均没有延伸到真实设备。
