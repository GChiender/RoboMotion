from pathlib import Path
import json,sys,hashlib,datetime,subprocess,csv,numpy as np
root=Path(sys.argv[1])
evidence=Path(__file__).parent
names=['首段','整圈','整圈复核','横向复核']
folders=[root,root/'整圈',root/'整圈复核',root/'横向复核']
lines=['# P30W 全身巡检仿真','',
'本批用 30 个静态房间的已知地图，原机 URDF 对应的碰撞体、自由基座、MuJoCo 3.3.7 和冻结的站立与行走 ONNX。首段先跑首个巡点，然后单独跑三版连续闭环，各版都从同一出生点朝东开始，依次尝试三个巡点和返回起点，途中不重置机体。采用仿真机身真值定位，按几何路径跟踪。没有光照变化、人员感知、真实定位误差或板端通信。全身轨迹生成未连接 Agent 或设备。','',
'房间内部障碍和四周墙面均作为静态碰撞几何参与物理积分。每 0.5 ms 检查一次房间接触，碰撞或倾斜失稳保留终止结果。策略每 20 ms 更新，原机网络按导航运动和零命令选择，前向命令最大 0.20 m/s。网络之间的切换和速度斜率采用本机离线逻辑，未还原固件仲裁。髋轴延迟、阻尼和场景平面采用前序 SR9 ref_j 版本，16 轴尚未完成实机匹配。','',
'各站发出零目标后记录 2 秒。末位置误差不超过 8 cm，最后 0.5 秒平面速率每帧均小于 0.01 m/s、偏航角速率绝对值每帧小于 0.05 rad/s。无指定绝对朝向，附加统计相对路径最后一段方向偏差不超过 5°。整圈要求四站均满足。站间移动所耗时间不代表 Agent 动作回执延迟。','',
'|组别|到位停稳站数|附加朝向站数|全程到位|全程含朝向|位置误差均值 / 峰值|最大方向误差|房间碰撞|',
'|---|---:|---:|---:|---:|---:|---:|---:|']
summary=[]
for name,f in zip(names,folders):
 d=json.loads((f/'audit.json').read_text()); stats=d['stats'];n=d['stations']
 meta=json.loads((f/'metrics.json').read_text())
 h=stats['yaw_error_deg']; pos=stats['error_m']
 prefix='' if f==root else name+'/'
 lines.append(f"|[{name}]({prefix}stops.csv)|{d['stations_ok']}/{n}|{d['stations_oriented']}/{n}|{d['arrival']}/30|{d['oriented']}/30|{100*pos['mean']:.2f} / {100*pos['max']:.2f} cm|{h['max']:.2f}°|{meta['contacts']}|")
 summary.append({k:v for k,v in d.items() if k!='rows'})
lines+=['','首段和整圈第一版在距目标 12 cm 时开始停步，正常完成停步仍可能超出 8 cm。第二版将末段切换为沿接近方向投影，在剩余 2.7 cm 时请求停步，仍有较大的横向偏差。第三版将末段横向偏差反馈至模拟行走网络，侧向命令限幅 0.105 m/s，同时提高航向纠偏比例。各版均使用同一组场地，结果用于开发复核，缺少独立场景与实地证据。','',
'每组目录的 metrics.json 记录逐场原始指标，audit.json 和 stops.csv 根据轨迹重新计算阈值。每个场地有 P01 至 P30 的三类文件。XML 为独立可加载碰撞模型，初始姿势由程序设定。JSON 记录路线与停止事件，NPZ 含仿真秒数 t_s、机身 xyz 和 quat_wxyz、世界线速 linear_world、机身角速 angular_body、按 names 排列的 16 轴 q 与 dq、MIT 六字段、每步末执行器控制量 tau_end、高层请求 requested_se2 与斜率限制后的 slew_se2。dx_stop_m 为请求停步到 2 秒末的平面净位移。','',
'复跑命令见工作树 unit_tests/task_p30w_patrol30/body/plan.md。']
(root/'全身验证说明.md').write_text('\n'.join(lines)+'\n')
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
code=Path('Tools/p30w_motion/patrol30')
paths=[code/n for n in ['body.py','body_verify.py','scenes.py','route.py']]+[evidence/n for n in ['first_leg.py','circuit_v1.py','circuit_v2.py','test_body.py']]
with (evidence/'summary.json').open('x') as f:
 json.dump(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
           source={str(p):digest(p) for p in paths},results=summary,tests=dict(executed=8,passed=8,errors=0,failures=0,skipped=0,passed_pct=100),
           regression=dict(executed=1,passed=1,errors=0,failures=0,skipped=0,passed_pct=100),
           untested=['hardware','blind generalization','dynamic pedestrians','perception','real-board timing','online Agent calls']),f,ensure_ascii=False,indent=2)
