# 双摄独立回环复核

- 基准见 plan.md。旧朝向识别记录只有折返角度，本轮先验证能否核对多圈，不用旧图像库。各步新增测试先跑 red*.log，缺待实现模块，在实现后保存 green*.log。另以 principal_only.py 作负对照，强制退回 ±180° 的表达后触发已知失败，principal_only.log 保留断言。
- 当前工作树执行 bash unit_tests/task_p30w_s2r_initial/optic/test.sh，final.log 16 项全部通过。历史相机 7 项见 regression.log。实际解释器与数值库版本见 final.log。
- 运行顺序为 scan、matches、freeze、score、sensitivity。完整复算命令、数据说明与边界见完整工程 实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/转向回环01/转向回环.md。未接设备与外网。
- replay.py 独立目录重跑图像提取并校验封存散列。audit.py 不导入待测程序，用 SciPy 复核原始 IMU 与仿真、插值、角度符号、各相机过零区间及 400 组计分。script.sha256 相对于工作树根，SHA256SUMS 相对于本测试目录。
