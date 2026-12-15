# P30W 手动双向转向离线复算

本工具只读取本台设备已封口的历史记录，计算输出写入新的本机实验目录。全流程不连接机器人，不连接 NAS，不改写原始记录或模型。

从本工作树执行一次完整复算。

```sh
cd $HOME/Workspace/RoboDog
Tools/p30w_motion/s2r/reproduce
```

第一行输出本次新目录。入口锁定本机既有环境与原始数据。系统 Python 用于 SciPy 拟合、CEM、OpenCV 和绘图。`p30-sim2sim` 的 Python 用于 MuJoCo 3.3.7、原厂 ONNX 和物理回放。依赖本机 `unit_tests/task_p30w_sim_real` 下的 SR9 物理参数及原厂控制代码、实测目录中的 URDF 与场景、LatentOS 解码器缓存、既有慢速场次四段记录。只从缓存解码历史消息。输入与脚本摘要见原批次的 `验收/实验索引.json`。基线结果目录为 `$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z`。

1. `identify`、`refine` 以首组拟合分方向的因果响应，用历史两段低速脉冲补充锚点。旧场另两段和第二组只复核。模型上的 first pair only 限定卷积核，低速锚点见 low_speed_development。
2. `s2r_physics` 用原始 MIT、板端时间和首帧状态开环积分，逐项检查力矩、失稳、时延边沿和接触力。`native` 是实机仲裁命令进入仿真原厂网络的完整闭环。`contact` 复验 36 套物理参数，未采用新参数。两类结果不能合并计分。
3. `train` 优化 4 个高层转向参数。`s2r_vision.build` 用第一组 JPEG 建库。`loop` 输出按回合重置相机和 20 ms 采样判定的单摄复核。首次开发的单摄 100 ms 结果只在原批次保留。`fuse` 首先重现独立选帧的失败，再以 `paired` 检查同步选帧。每帧的运行计时随机器负荷变化。
4. `assess` 重算转向、逐轴误差和末段判定。`figure` 生成对照图。入口不生成手写说明、实验归档、旧版本或数据库。完整复算可与原批次的 `验收/复算结果.json`、`16轴实机对照.csv`、`双摄转向逐次结果.csv` 对照。首次测试证据在 `unit_tests/task_p30w_s2r_100859`。
5. 归档程序单独维护。`Tools/p30w_archive/p30w-backup validate` 在本机临时表恢复原批数据。`sim-index` 冻结原批仿真文件并回读本机副本。真实上传单独使用 备份说明（../../p30w_archive/README.md） 中的交互入口。

本场模型只用于离线研究高层转向。质检失败和未验证项见原批 `验收/本机仿真训练报告.md`。
