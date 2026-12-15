# 用 Agent 调度 P30W 离线巡检

打开巡检环境索引（../../../unit_tests/task_p30w_s2r_lighting/main/巡检环境.html） · 对照返航路线（../../../unit_tests/task_p30w_s2r_lighting/main/返航对照.html） · 查看光照影响（../../../unit_tests/task_p30w_s2r_lighting/view/正式/双摄光照.html） · 读实验结论（../../../unit_tests/task_p30w_s2r_lighting/main/双摄光照.md） · 项目目标（项目目标.json）

**目标为 Agent 调度本台 P30W-C0-HW0D3 巡检。** 从任务提案、三站拍照、异常停车、恢复到返航和存证，先在至少 30 个不同仿真环境中检查，再以独立实机数据校验适用范围。当前入口只运行本地 MuJoCo。使用原机 URDF、既有 SR9 和 LangGraph。混合架构和 GPTAgent 的提案来自离线脚本，分配的地图不同。尚未验证在线推理、实机部署和失联后自动蹲下。

## 查看地图

历史索引表（../../../unit_tests/task_p30w_s2r_jointpatrol/main/环境索引.csv） 记录 396 个不同几何布局和 107 个类别。每张图有唯一的厘米栅格和归一形状哈希。每图从历史路径按字典序取一个样例，在本机回读校验。384 条样例的结束码为 complete，另 12 条有失败或提前结束。样例覆盖多个版本，不能由此计算当前策略的泛化通过率。页面最多等间隔显示 501 个机身平面位置，取自历史仿真的 plant 数据，起止均保留。新一轮判定与历史轨迹分区显示。

选“仅显示本轮改线地图”。同一光照下，改动一个返航导航点，32 图分别重跑空场、前方单次横穿、后方预警。相同条件使用两条路线共 192 次，未新增地图。三项均过由 0 图变为 27 图，严格通过由 15/96 变为 91/96。W105 和 W112 单穿提前失败。W106、W116 和 W125 后向完成了任务，但静止后速度再次越界。保留初始阈值与全部证据。

|布局类别|三项均过|待复核地图|
|---|---:|---|
|回收分拣|4/4|无|
|机电装配|4/4|无|
|包装复核|2/4|W105、W106|
|工具周转|4/4|无|
|冷链分配|3/4|W112|
|配电维护|3/4|W116|
|滤材制造|3/4|W125|
|工件清洁|4/4|无|

## 从当前工作树调度

用以下命令检查、运行或复核。默认只显示结果摘要。队列先核对全部输入，禁止重复项，最多 96 个。每个请求都从头重跑，在临时目录核对轨迹、影像、审批和三站签收。单项 reproduced 表示复现原记录，patrol_ok 表示通过筛查。正常队列返回 0。碰到任一失败立即返回 3，后续保留在 remaining，不自动执行。

```bash
cd $HOME/Workspace/RoboDog
p=Tools/p30w_motion/s2r_lighting/rerun.sh
"$p" inspect 改线空场 W112
"$p" run 改线后向 W106
"$p" queue 改线空场/W101 改线空场/W102
```

顺序通过的回执（../../../unit_tests/task_p30w_s2r_lighting/main/放行.json） · 第一条转复核的回执（../../../unit_tests/task_p30w_s2r_lighting/main/阻断.json） · 两条路线逐图结论（../../../unit_tests/task_p30w_s2r_lighting/main/调度.json）

|命令参数|作用|
|---|---|
|`fleet`|查看 32 图两条路线各三项结果，不下发任务|
|`queue 原路空场/W101 原路空场/W102`|复现第一条失败即停止的例子|
|`coverage`、`atlas`|核对 396 图的历史样例与索引网页|
|`verify`|复核两套场景设计、逐项哈希、6 次单条和队列的 3 次复跑证据、数据库联接|
|`check 8`|基于保存的物理结果逐帧重绘、重评并对照表格|
|`simulate 8`|全量重跑 192 个物理任务再逐帧对照，耗时较长|
|`motion verify`、`real verify`、`guard verify`|核对真实双摄时钟、像素与候选规则|
|`settle verify`、`approach verify`、`view verify`|复核后向余摆、签收误差、照明页面|
|`restore`|在临时空间从本地归档回读，重建索引与两份对照页，结束后清理临时副本|

## 数据检索与本地恢复

SQLite 巡检库（../../../unit_tests/task_p30w_s2r_lighting/main/巡检.sqlite3） 的路径以完整工程的 实验/P30W_仿真训练/手动双向三圈_20261212T100859Z 为根。lighting_patrol 按 variant、cohort、site、batch 联接。不要只按轨迹哈希拼接多次实验。lighting_three_way 对应同一任务的上版、光照、改线三套数据。lighting_real_motion 单独保留实录 D。

```sql
SELECT site,cohort,reason,complete,qualified,path,frames_path
FROM lighting_patrol WHERE variant='改线' AND qualified=0 ORDER BY site;
SELECT scenario,site,base_qualified,lit_qualified,new_qualified,old_lens_m,new_lens_m
FROM lighting_three_way WHERE site='W101';
SELECT variant,cohort,site,station,photo FROM lighting_stations WHERE pending=1;
SELECT count(*),sum(three),sum(strict) FROM lighting_real_motion;
```

回读回执（../../../unit_tests/task_p30w_s2r_lighting/main/回读.json） · 备份目录（../../../unit_tests/task_p30w_s2r_lighting/main/备份目录.json） · 测试结果（../../../unit_tests/task_p30w_s2r_lighting/main/summary.json） · 本层复验包（../../../unit_tests/task_p30w_s2r_lighting/复验源码和测试.tar.gz） · [上一版依赖](../s2r_scenecam/README.md)

本轮向本地追加 5,664 个路径，回读 41 层共 142,521 个路径，恢复后的库和两张对照页面均核对哈希。巡检环境索引另从历史原始轨迹及本版库复算，随复验包保存。复验包只含本层代码、页面、表和日志，需要同时保留原始实录、上游工程、数据归档、运行环境和权重。未完成 NAS 本批上传、回读或异机恢复。现场仍需两场各至少 5 组的独立记录、外部位姿与相机外参、板端时标、遮挡及面板真值。

本轮路线改动未处理折返重规划、面板假正常和失联状态恢复，也没有补齐实机动力学误差。持续检查时先保留本次基线，把早段姿态和后向回摆分开对照，保留失败样本。
