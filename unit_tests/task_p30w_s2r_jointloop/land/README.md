# P30W 独立几何复核测试

范围为视觉/独立定位01 与 Tools/p30w_motion/s2r_jointloop/land*.py。只读历史仿真。输入与未测项见 plan.md、tests.json 和归档独立定位.md。所有命令在 p30-sim2sim 运行，复算命令见归档文末。
 
- test_land.py 从 red.log 到 green.log。初次 1 条四元数符号等价测试已经通过，另 7 项失败。验证首交深度、高度、局部收敛、偏移冲突、无图、单方向退化与时标上界。
- test_replay.py 从 replay_red.log 到 replay_green.log。先使用尚未实现的回放接口，验证无真值判定、共同偏移、拒绝不能升级、采样索引、动态遮挡、独立裁判。
- test_oracle.py 从 oracle_red.log 到 oracle_green.log。验证 MuJoCo 独立射线、倾角、误收与误拒分母。test_walls.py 从 walls_red.log 到 walls_green.log。校验地标移除与大量回波仍退化。初版占位方法抛出的 NotImplementedError 在对应原始日志保留。
- prepare.log、infer.log、audit.log、walls.log 与 verify.log 分别为构建、无真值推理、盲态后评分、空场和完整复核。所有当前复算一致。此处没有开放现场授权。时间和各入口命令在 tests.json。
