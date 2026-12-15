# 地形试验回归

设计及附加预热对照见 plan.md、wait_plan.md。red.log 到 green.log 为真实斜面、重力和材料边界；red2.log、red3.log 到 green4.log 为混合区真值和额外预热。green3.log 运行时独立核验脚本尚未完成，因此未发起加长预热，green4.log 通过后才运行。red4.log 到 green5.log 单独检查路线完成但穿越停稳超时。run.log 与 run_wait.log 在原仿真目录以外留存控制台结果，未记录路线完成之外的验收通过信息。score.log 和 final.log 为逐条独立回读。7 项单测和报告命令见本场 视觉/地形复核01/地形巡检复核.md。learn 目录另有 4 项测试。
