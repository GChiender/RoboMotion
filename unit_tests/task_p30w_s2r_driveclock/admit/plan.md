# 两场坐站的板端预检

复用 s2r_transfer.sessions 的原机解码和三路审查、task_p30w_sim_real/cycles/cycle.py 的原厂坐站边沿。补齐逐次 5 秒静立指令、前后各 2 秒无其他起身动作的连续性核验，以及两场各至少五次的分场和留出开封顺序。结果仅为板端候选。缺外部位姿时禁止通过整体验收。

按旧实录逐段对照并测试 5 秒临界、间断、不完整片段和重复场次。封存凭据不符或标定场不足五组时不打开第二场。仅离线读取，回放写独立目录。

执行 `bash unit_tests/task_p30w_s2r_driveclock/admit/replay.sh verify` 核对文件摘要并重做历史回归。
