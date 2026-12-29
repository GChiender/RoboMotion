# 轮速更准，为什么转角反而偏得更多

分组评估会用实测初态重置每组。这样便于比较同一起点，却可能掩盖停车后再启动时遗留的步态时钟。本次将 D04 到 D07 串成一段，只在开始前使用一次关节和姿态初值，随后在 50 Hz 的指令时钟上连续计算 2,383 拍。

## 连续回放

| 控制器 | 轮速反馈 RMSE，rad/s | 腿位 RMSE，rad | 整段偏航 RMSE | 末半秒偏航误差中位数 |
| --- | ---: | ---: | ---: | ---: |
| V0.2 | 2.870 | 0.0929 | 8.36° | −12.38° |
| V0.3.1 | 2.001 | 0.0406 | 4.29° | −3.16° |
| V0.3.5 | 2.002 | 0.0406 | 2.70° | −5.46° |
| V0.3.7 | 1.471 | 0.0282 | 4.70° | +8.52° |

[V0.3.5](../Tools/p30w_motion/core_v03/settling/__init__.py)保留步态时钟。[V0.3.7](../Tools/p30w_motion/core_v03/idle/__init__.py)在行走模式下等待连续 75 拍零请求，同时检查最近 10 拍的静稳观测，再清除旧相位。轮速和腿位误差下降，整段偏航误差却上升了 2°。在 1.5 秒附近改变停顿长度仍可能改变重启结果。比较时应保留短停、长停和换向三个条件。

历史输入中 D06 与 D07 存在主机间隔异常，原厂模式没有同步观测，仿真统一使用行走模式。G04 的一次训练触发 KL 停止条件，未启用残差。上表比较解析控制器的离线结果，未评估真机闭环转角精度。

## 左右转如何配对

G05 开发集按历史动作、停顿、相位格、非零请求拍数、摩擦和执行时序匹配。非零输入为 164 拍的 5 对请求各有 24 种条件。左转 120 条的停稳角差都超过 2°，右转 120 条均未超过。它们是同一批请求的扰动条件，不能当作 240 场独立实测。

| 方向 | 回零时角差 | 随后 100 ms 增量 | 其后增量 | 停稳时角差 |
| --- | ---: | ---: | ---: | ---: |
| 左 | +1.208° | +0.530° | +1.089° | +2.827° |
| 右 | −0.278° | +0.107° | +0.395° | +0.224° |

左右差异在回零前已经出现。排查时先锁定输入长度，再检查回零状态、头 100 ms 和余转。可从[制动分组](../unit_tests/task_p30w_settle_g05/brake_blocks.py)、[方向对照](../unit_tests/task_p30w_settle_g05/brake_mirror.py)和[覆盖判据](../unit_tests/task_p30w_settle_g05/brake_coverage.py)阅读具体算法。

## 直接运行的检查

以下命令从仓库根执行。第一组使用 Linux 系统 Python 3 和构造的手柄记录，检查轴映射、速度来源和失联后的锁定与恢复。未连接手柄或机器狗。

```bash
/usr/bin/python3 -B -m unittest -v \
  Tools.p30w_motion.tests.test_gamepad \
  Tools.p30w_motion.tests.test_velocity_owner \
  Tools.p30w_motion.tests.test_link_stop
```

第二组使用 Python 3.11、NumPy 和 MuJoCo，核对频率、等效关节指令与相对相位。无需历史记录。

```bash
PYTHONPATH="Tools/p30w_motion:unit_tests/task_p30w_core_v03" python3 -B -m unittest -v \
  test_signals.Signals.test_A1_clock \
  test_signals.Signals.test_A2_pd \
  test_signals.Signals.test_A5_relative_phase
```

## 有条件复算的部分

- [动力学提取](../unit_tests/task_p30w_core_v01/extract_plant.py)需要本地已校验的仿真资产。[世界模型](../Tools/p30w_motion/core_v01/world.py)使用配套的 plant.xml 和 plant.json。
- [谐波拟合](../unit_tests/task_p30w_core_v03/build.py)和[修正项计算](../unit_tests/task_p30w_core_v03/trim.py)需要经授权的同版标定输入。V0.3 依赖生成的 wave.json、trim.json 和对应摘要。
- 各组的归档核对及完整仿真还需要匹配的历史清单、数据和原厂资源。这些输入、训练权重和工作站索引没有随仓库发布。请保留源码中的完整性检查。离线速度预览、指令回零和物理停稳分别记录。
