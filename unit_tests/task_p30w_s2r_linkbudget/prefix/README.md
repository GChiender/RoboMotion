# 策略时钟复核

在工作树根执行 `bash unit_tests/task_p30w_s2r_linkbudget/prefix/replay.sh verify`，先核对文件摘要，再用临时目录重做五段标定和 D12 验证，逐字节比较全部 CSV 和 JSON。说明页随结果复制，复算依赖 s2r_support 归档、原始记录、本机 Ruckig 和 p30-sim2sim 环境。首轮目录保留原始约束、五段标定及其拒收复现。

`tests.sh red`、`tests.sh green`、`tests.sh regression` 在各自阶段调用，命令、时间和输出存入本目录 unit_tests。P1 的旧实现未处理漂移，第一次断言失败。P7–P9 的初始实现返回全域，三项断言失败。最终单元 9/9 通过，旧组回归 21/21 通过，两组均 100%，失败、错误和跳过均为 0。未测实机、实际接口或独立场，未修改权重。本地发布后只使用 verify 复核，避免向已封存证据目录追加记录。
