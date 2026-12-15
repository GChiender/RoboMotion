# 离线任务图验收
以冻结 36 图 counts 与 tasks 核实 dispatch 步序，真实 LangGraph Engine、router、protocol、Guard v3，内存 SQLite。两种脚本提供者顺序。先测提议与到位回执不可混用、错误放行检测，后扫全图，分别记录拒绝、重复、超时、断连和已有合法整队列的行为。保持原有预算。断连要区分 connected=false 与仅候选提供者异常，不能将后者偷换成前者。仅任务协议检查。
