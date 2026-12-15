# 长停复核离线证据

目标与已冻结的场次设计见 plan.md，主结果以后追加的时延与偏角对照见 age.md。只读仿真，未打开任何任务账本或批准接口。所有入口及统计的原始散列见归档“视觉/长停复核01/恢复清单.json”。

- red.log、green.log 是未提供必要证据时的默认拒绝、图像和模拟确认绑定、时序与心跳约束。
- replay_red.log、replay_green.log 是物理裁判、估计停稳和虚拟双摄横穿时序。experiment.log 记录完整运行结果。
- age_red.log、age_green.log 是误判分母与共同安装角扰动。age.log 包含补充观测时延比较，第二批未改阈值。
- broken_red.log 实测格式错乱会使解包报错，新增格式检查后按默认拒绝处理，broken_green.log 为 13 项最终测试。verify.log 完整重建所有结果进行逐值核验。尚未测试真实相机、外部认证、真实网络、设备控制及跨场精度。
