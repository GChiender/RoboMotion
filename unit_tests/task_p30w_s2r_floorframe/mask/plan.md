# 近障自遮挡与失束复核

复查原 34 场低障及其配对空场轨迹，按原机模型碰撞几何逐束求交。两个高度分别校核，比较居中、前移、侧向和多视点，检查有无相邻有效回波、丢束或误判。门控只比较可见量程和规划地图，独立反事实只使用原轨迹分歧前记录。无硬件，不修改运动模型。单独校验量程原点、外廓变换、近处遮挡优先级、完全不可见、掩码共因与漏报边界。

## 核对与复跑

正式报告（正式/报告.md）比较原机简化网格与闭环所用碰撞体。24 个新增测试及上一轮 scan 7 个、score 5 个测试和复算过程见 测试记录（unit_tests/tests/evidence）。原始输入依赖本台设备的 URDF、同目录原机 XML、六个去重 STL 文件、上轮配对工单、仿真模型和标定版本。独立回放最多用三个工作进程，不接实机。

实际仿真入口为 s2r_floorframe.mask_live.frame。按闭环每个仿真工作进程一个写入者的约定，在独立 MjData 中按当前 qpos 恢复碰撞体变换，不修改运行中的模型与状态。pose 是场景成像使用的 x、y、航向，local 是地图预测的定位量。mount 是沿机头前移距离或纵向与横向二元组。z 为水平面离地高度。loss 是 360 个布尔值的缺测掩码。alarm 为两束占用，blind 为前方有缺测或本体挡住，strict 是任一项成立。接口只产观测，不发控制。报告的前方三连缺束是额外对照。

逐束表中 expected 由已知地图与模拟定位计算，empty 和 measured 为配对空场与新增障碍的无偏距离，short 判定时另加 0.05 m。self 为第一个机身命中距离，无命中填 −1。geom 为 MuJoCo 编号，碰撞体编号对应各工作进程装入的参考世界，跨场比较使用 part。临近时序每单为首次出现低障的扫描及此前 10 个静态场景时刻，含两机位、两高度和两种几何。

本地 索引.sqlite3 的 source、positions、rays、loss、motion、by_mount、by_loss 分别对应工单来源、机位、逐束、失束、临近时序、机位汇总和压力汇总。视图 model_pair 用场地和首次扫描时刻连接逐束与配对源摘要。以下命令从工作树根复验。

```bash
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
t=unit_tests/task_p30w_s2r_floorframe/mask
"$py" -B -m unittest discover -s "$t" -p 'test_mask*.py'
"$py" -B -m s2r_floorframe.mask_run --verify
sha256sum --quiet -c "$t/SHA256SUMS"
```
