# P30W 图像等效时移

验收范围见 plan.md，随 D1 参数一起固定。主分析依次包括 image.py 的积分、时间分组，以及 image_run.py 的 D1 拟合、封存和 D2 固定复验。后两项仅作诊断，image_regions.py 在不同画面区域重新算相邻帧位移，image_controls.py 则在真实时标上加入假定时移的合成积分。

各阶段先写测试再实现，red*.log 为模块缺失时的失败，green*.log 和 final.log 为实现后通过记录。D1.log 和 D2.log 为先后运行的命令输出，regions.log 和 controls.log 保留对照。独立复核首次 verify.log 把目录内三个非帧事件也纳入记录，计数检查拒绝。verify.py 已按原始清单仅取 0000001 至 0000009 的九个相机分片，见 verified.log。rebuild.log 对应数值结果重建。regression.log 对应旧视觉回环代码的 16 项测试。

程序散列 script.sha256 以工作树为根，测试 SHA256SUMS 以当前测试子目录为根。完整命令、参数及边界见完整检出的 实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/图像时移01/图像时移.md。未写出原始图像、个体信息或可执行实机指令。
