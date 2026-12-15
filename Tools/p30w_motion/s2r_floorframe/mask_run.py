"""Independently rebuild the local ray-casting archive without any live device."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import mujoco as mj
from s2r_hipphase.frame_delay import dump
from s2r_impact.archive_local import b
from .mask_model import HOME,PARENT,XML,MESH,sha,require,sessions
from .mask_audit import run,candidates
from .mask_stats import stats,index,DB,NAMES

def report(views,pressure):
    table=['|低位扫描机位|机身及腿轮平均遮挡束数|前方平均遮挡束数|无遮挡有效束数均值|无遮挡首拍检出|实际投影首拍检出|',
           '|---|---:|---:|---:|---:|---:|']
    for mount,label in [('C','居中'),('M','前移 0.32 m'),('F','前移 0.40 m'),
                        ('L','前左'),('R','前右'),('B','后移 0.40 m')]:
        r=views['mesh',.12,mount]
        table.append('|'+label+'|{avg_masked:.2f}|{avg_front_blind:.2f}|{avg_ideal_short:.2f}|'
                     '{ideal_alarm}/34|{alarm}/34|'.format(**r))
    loss=['|压力条件|组合数|前中单点|前左和前右|前中加左右|',
          '|---|---:|---:|---:|---:|']
    for name,label in [('nominal','无丢束'),('iid01','独立丢 1%'),('iid10','独立丢 10%'),('iid30','独立丢 30%'),
                       ('iid50','独立丢 50%'),('arc08','同向缺 8 束'),('arc16','同向缺 16 束'),
                       ('arc32','同向缺 32 束'),('surface','目标回波全失')]:
        group=[pressure['mesh',key,name] for key in ('F','LR','FLR')]
        loss.append('|'+label+'|'+str(group[0]['samples'])+'|'+'|'.join(str(x['range']) for x in group)+'|')
    return """# 低障碍扫描的腿轮遮挡与丢束

**下一步仿真可优先用前移 0.40 m、离地 0.12 m 的水平扫描。** 在既有 34 个场地首次可见的扫描拍，前移后两套机身几何都检出 34 次。居中时原机简化网格检出 32 次，仿真碰撞体检出 31 次。前移 0.32 m 在本组也全检出，0.40 m 的平均可用目标束更多。以上只支持候选方案比较，机身安装、传感器信噪比和制动效果尚需单独验证。

## 同一时刻比较

逐场重读上一轮低障 range 与配对 clear 的轨迹、控制、传感器、日志及牌面摘要。共 34 对，障碍出现后按 100 ms 网格向上取首次扫描，不按已经作出停车建议的旧帧筛选。P75 的障碍在 44,600 ms 出现，旧方案到 44,700 ms 才检出，44,740 ms 才通知。本报告以 44,600 ms 为该场的对照时刻。核验两臂在旧停车请求前的状态和指令共有前缀。结果只比较分歧前观测，未把分歧后的旧运动计作新策略轨迹。

每个时刻恢复机身位置、四元数和 16 个关节值，按实际关节索引排列。分别投射标定后的 35 个 MuJoCo 碰撞几何体 proxy 和同机 17 个简化视觉 STL 网格 mesh。原机 XML 与仿真关节零位有差别，回放以两者的零位差换算关节坐标，逐帧核对每个刚体的位置和方向。居中与前移 0.40 m 的 48,960 组角度和高度记录包含两套几何，对 97,920 次求交同时用批量和逐射线算法复查。两套计算使用同一几何库，不能视为独立实机测量。

原地图为期望量程，新增障碍为高 0.20 m、宽 0.10 m 的方柱。每平面每度一束，方向 0° 沿机头向前。扫描基点随航向平移，水平高度固定。先比较机身和场景谁先挡住射线，再给可见环境回波增加 50 mm 正偏差。判据沿用本轮前的条件，回波比地图预期短超过 0.16 m，且落点距机身外廓不超过 0.31 m。至少两束角度相邻才报告占用，包括跨越 359° 与 0°。被机身遮挡或无回波的方向不投占用票。

## 哪些部位挡住了视线

下表为简化网格结果。前方指 −60° 到 +60° 的 121 束。前左与前右均前移 0.40 m，再各向左或右移 0.16 m。无遮挡列用于区分基点变化和腿轮遮挡的作用。

"""+"\n".join(table)+"""

- 居中低位扫描每圈平均被腿部挡住 61.76 束，被轮挡住 48.41 束。P75 即使不计自遮挡也未满足两束规则。P116 在加入简化网格后未满足，碰撞体近似另外还会漏掉 P69。具体见下列角度，角度以对应虚拟扫描点为原点，左右置换或前移都会改变方位。
- P116 的 325° 至 329° 共五束全部先碰到右前小腿，两种机身模型结果相同。前移后恢复 300° 至 308° 共九束。P69 的 32° 至 34° 三束受左前小腿影响，视觉网格只挡住第 34°，碰撞体还挡住第 33°，仅余一束。P75 居中只有 359° 一束符合，前移后有 356° 至 359° 四束。
- 前中低位的两类平均遮挡降至 55.50 束和 40.85 束，剩余遮挡都在前方扇区外。每场首拍及此前 10 拍共 374 个状态，0.12 m 和 0.45 m 的前中扫描没有前方自遮挡。高位无法看到该低障碍，独立高位首拍检出 0/34。
- 两套几何对上部外形的估计差异较大。居中 0.45 m 扫描中，碰撞体平均 105.21 束先碰机身箱体，简化视觉网格没有机身命中。不能用碰撞体近似直接估算真实外壳遮挡。机身矩形只用于近距判定。
- 各扫描点采用水平虚拟截面，没有模拟固定支架随机身俯仰滚转、支架遮挡、实际近场盲区或安装干涉。左右位置比前中更靠近腿轮，安装需另核尺寸。

## 多视点和反光缺测

下表为 0.12 m 简化网格的占用检出次数。同一视点内先完成两束判断，任一视点检出即报告，禁止跨视点拼凑两束。独立丢束每场 512 次固定种子抽样。连续缺束每场穷举 360 个起始方位，各视点共用相同方位。全失条件只在传感器模型中去掉全部先命中新增物体的回波，接收器不获得物体标签。这些是假定的回波失效模式，未实测反射率或丢束概率。

"""+"\n".join(loss)+"""

左右双点能减少部分角度缺口，但目标表面从所有视点都没有回波时仍然全漏。该极端条件下前中保守策略会因前方观测不足而要求等待，不能把等待算成识别出障碍。

## 保守拒绝的代价

前中视点在无丢束时，配对空场无占用报警。若前方只要有一束缺测就撤回，独立丢束 1% 时空场会额外等待 12,280/17,408 次；改成至少连续三束缺测才撤回，只额外等待 2 次。丢束 10% 时三束方案在空场额外等待 1,815 次，存在障碍时仍有 16 次未要求撤回。三束阈值是探索性对照，未替换物理闭环中的严格规则。现有证据不足以把部分未知方向当作可通行。

[逐束首个命中](逐束.csv) · [机位汇总](机位汇总.csv) · [逐场机位](机位.csv) · [临近时序](临近时序.csv) · [压力汇总](压力汇总.csv) · [失束明细](失束.csv) · [工单来源](工单来源.csv) · [模型与索引校验](验证.json)
"""

def build(tmp):
    sources,positions,beams,losses,history=run()
    views,pressure=stats(positions,losses)
    tables=sources,positions,beams,losses,history,views,pressure
    by={(x['model'],x['z'],x['mount']):x for x in views}
    stress={(r['model'],r['view'],r['condition']):r for r in pressure}
    require([x['site'] for x in sources if x['capture_ms']!=x['reference_capture_ms']]==['P75'],'late')
    require(by['mesh',.12,'C']['missing']=='P116,P75' and by['proxy',.12,'C']['missing']=='P116,P69,P75','coverage')
    for model in ('proxy','mesh'):
        require(candidates(beams,'P116','C',model)==dict.fromkeys(range(325,330),'FR_calf'),'right calf')
        require(candidates(beams,'P116','F',model)==dict.fromkeys(range(300,309),'-'),'right shift')
        require(candidates(beams,'P69','C',model)=={32:'-',33:'-' if model=='mesh' else 'FL_calf',
                34:'FL_calf'},'left calf')
        require(candidates(beams,'P75','C',model)=={359:'-'} and
                candidates(beams,'P75','F',model)==dict.fromkeys(range(356,360),'-'),'beam count')
    require(all(x['alarm']==(x['z']==.12) and not x['clear_strict'] for x in positions if x['mount']=='F'),'front')
    require(not any(x['clear_strict'] for x in history if x['mount']=='F'),'nearby')
    require(all(x['range']==0 for x in pressure if x['condition']=='surface'),'correlation')
    folder=tmp/'正式'
    folder.mkdir()
    for name,rows in zip(NAMES,tables,strict=True):dump(folder/(name+'.csv'),rows)
    meta=dict(offline=True,hardware=False,prior=PARENT,urdf=sessions.SHA,xml=XML,mesh=MESH,
              mujoco=mj.__version__,pairs=len(sources),ray_checks=2*len(beams),
              pose_max=max(x['pose_error'] for x in sources),ray_max=max(x['ray_error'] for x in sources),
              sqlite_sha256=index(tmp/DB,tables))
    (folder/'验证.json').write_text(json.dumps(meta,indent=2)+'\n')
    (folder/'报告.md').write_text(report(by,stress))
    for path in folder.iterdir():b.inspect_sim(path)
    print(meta['sqlite_sha256'],meta['ray_checks'])

def main():
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    with TemporaryDirectory(dir=HOME) as d:
        tmp=Path(d)
        build(tmp)
        if args.verify:
            def hashes(base):
                return {p.name:sha(p) for p in [base/DB,*(base/'正式').iterdir()]}
            require(hashes(tmp)==hashes(HOME),'reproduction')
        else:
            require(not (HOME/'正式').exists() and not (HOME/DB).exists(),'already sealed')
            for name in ('正式',DB):(tmp/name).rename(HOME/name)
    print('verified' if args.verify else 'built')
if __name__=='__main__':main()
