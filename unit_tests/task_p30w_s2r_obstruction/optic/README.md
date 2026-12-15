# 第一站光学复核

结果见 正式报告（正式/报告.md）。接口在 `Tools/p30w_motion/s2r_obstruction/`，主任务使用 `optic.render` 和 `optic_gate.StationGate.sample`。识别器 `optic.read_rgb` 只接收单张 uint8 RGB 图。单次观察不会直接产生行走许可。模拟前摄，未接实机，也未训练模型。

## 复验

从工作树根目录执行。固定依赖见 `summary.json`、`正式/来源.json` 和 `正式/增益设计.json`。需要上层三十类清单、原始几何、预案、场景清单与历史视场参数。

```bash
t="$PWD/unit_tests/task_p30w_s2r_obstruction/optic"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
bash "$t/replay.sh" verify
taskset -c 28-31 "$py" -B "$t/recheck.py"
```

第一行核对哈希并跑单元测试。第二行在独立临时目录重跑 O4、O5 和 O6，对 11 份表格及参数逐字节比较，完成后仅清理该临时目录。已实跑通过，见 `recheck.log`。O6 重算沿用本次冻结的 `姿态原点.csv`，避免其他任务后续重试改变分母。若要从主实验的原始 normal 运行目录重新取样，用 `"$py" -B "$t/posture_trial.py" 新目录`。仿真工单需保存在同级 `main/实跑`，原工单签收日志及图像摘要在冻结表中。若重试后记录发生变化，应另列来源和分母。

单独重跑只写入新目录。首次分步使用以下命令的等价形式，随后将 O5 和 O6 生成的六份文件与 O4 并列保留在 `正式/` 中。增益与姿态检查为独立测试，不被主任务模块导入。

```bash
out=$(mktemp -d)
bash "$t/replay.sh" run "$out/panel"
taskset -c 28-31 "$py" -B "$t/gain_trial.py" "$out/panel" "$out/gain"
taskset -c 28-31 "$py" -B "$t/posture_trial.py" "$out/pose" "$t/正式"
taskset -c 28-31 "$py" -B "$t/preview.py" "$out/preview.png"
```

## 证据

场景 O1 至 O6 见 `plan.md`、`gain_plan.md` 和 `posture_plan.md`。单元测试 26/26 通过，100%，失败、错误、跳过均为 0。失败断言、修复后重跑和回归的命令、UTC 时间及原始日志在 `unit_tests/task_optic/evidence/`。阶段摘要见 `summary.json`。首次 GREEN 因缺少 SciPy 导入失败，已用 NumPy 替代并重跑，不计入成功测试。O4 分母测试更正前后两次 RED 都有留档。正式测试数据另计。

!第一站合成前摄案例（preview.png）

预览来自 W132。第一排为封路、通行、无牌和遮挡。第二排为偏航后的封路和通行、纯色干扰及局部遮挡。第三排为弱光封路和通行、背向封路和通行。每幅图都对照了对应的 RGB 哈希。材质、照明和虚拟牌为合成设定，地板纹理含浮点取模引起的细点，不能用于推断真实地面特性。
