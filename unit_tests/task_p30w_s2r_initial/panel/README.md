# 告警挂起验证

- 原始分类器和巡检程序均只读。封装层 s2r_initial.panel_loop 仅在每个进程的独立仿真任务内临时接入 s2r_jointloop，结束还原。每场创建全新的仅追加事件日志。未处理的检查没有自动解除入口。
- red.log 到 green.log 验证普通、异常、未知、时效、不可重用、归档和写入错误。audit_red.log 到 audit_green.log 验证连续时间、持续阻塞和物理稳定窗。drift_red.log 到 drift_green.log 验证稳定不等于无位移。
- 归档 视觉/告警挂起01/告警挂起.md 中含复核命令。run.log 为 20 场完整联调，audit.log 为封存旧档比较与重启，drift.log 为零速延长，verify.log 为最终一致性复验。
- 复核旧场 reference 仅使用 异步联调01/main。现有现场巡检、身份授权和真机设备均不属于本任务。
