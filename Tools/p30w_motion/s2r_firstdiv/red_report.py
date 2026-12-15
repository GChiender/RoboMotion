"""Audit and export one fresh red_patrol run. Re-running with --verify is read-only."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sqlite3
import numpy as np
from s2r_impact.archive_local import b
from .red_patrol import CASES,PARENT,inputs,stamp,read,dump,sha,require
from .red_audit import check,references,stress,REF,CONTROL

def ordered(expected,actual):
    def keys(data):return [(r['site'],r['case']) for r in data]
    require(keys(expected)==keys(actual) and len(set(keys(actual)))==len(actual),'order coverage')
    return True

def audit(folder,workers):
    config=json.loads((folder/'方案.json').read_text())
    site,case=config['site'],config['case']
    require(config==stamp(site,case),'version')
    refs=references()
    tasks=inputs(site,case)
    records=read(folder/'工单.csv')
    brakes=read(folder/'制动.csv') if (folder/'制动.csv').is_file() else []
    ordered([e for e,r in tasks],records)
    ordered([r for r in records if r['stop_ms']!='-1'],brakes)
    stopped={(r['site'],r['case']):r for r in brakes}
    jobs=[]
    for p,rec in zip(tasks,records,strict=True):
        s,c=rec['site'],rec['case']
        jobs.append((folder,p,rec,stopped.get((s,c)),refs[s,REF[c]],refs[s,CONTROL[c]]))
    with ProcessPoolExecutor(min(workers,len(jobs))) as pool:
        results=list(pool.map(check,jobs))
    rows=[r for r,_ in results]
    pairs={(r['site'],r['case']):low for r,low in results}
    trials=[]
    for s in sorted({r['site'] for r in rows}):
        if (s,'low') in pairs and (s,'clear') in pairs:
            require(all(r['high_hit']==0 for r in rows if r['site']==s),'high channel')
            trials.extend(stress(s,pairs[s,'low'],pairs[s,'clear']))
    return rows,brakes,trials

def totals(rows,brakes):
    result=[]
    for case in CASES:
        arm=[r for r in rows if r['case']==case]
        if not arm:continue
        stops=[r for r in brakes if r['case']==case]
        reasons=Counter(r['reason'] for r in arm)
        delays=[int(r['world_ms']) for r in stops]
        result.append(dict(case=case,n=len(arm),complete=sum(r['outcome']=='complete' for r in arm),
            occupied=reasons['occupied'],uncertain=reasons['uncertain'],stale=reasons['stale'],
            primary_alarm=sum(r['a_hit'] for r in arm),secondary_alarm=sum(r['b_hit'] for r in arm),
            high_alarm=sum(r['high_hit'] for r in arm),
            false_stop=sum(r['hazard']=='0' and r['stop_ms']!='-1' for r in arm),
            valid_stop=sum(int(r['safe']) for r in stops),contact=sum(int(r['contact']) for r in stops),
            original_overlap=sum(int(r['base_contact']) for r in stops),
            legacy_false=sum(r['hazard']=='0' and r['legacy_stop_ms']!='-1' for r in arm),
            min_delay_ms=min(delays,default=None),max_delay_ms=max(delays,default=None),
            min_m=min((float(r['min_m']) for r in stops),default=None),
            max_mm=max((float(r['peak_mm']) for r in stops),default=None),
            max_final_ms=max((int(r['final_ms']) for r in stops),default=None)))
    return result

def pressure(trials):
    return [dict(condition=name,**{field:sum(x[field] for x in trials if x['condition']==name)
                for field in ('n','detected','uncertain','release','false_stop')})
            for name in dict.fromkeys(x['condition'] for x in trials)]

def index(path,tables):
    require(not path.exists(),'existing index')
    db=sqlite3.connect(path)
    try:
        for table,rows in tables:
            if not rows:continue
            fields=list(rows[0])
            names=','.join('"'+x+'" TEXT' for x in fields)
            values=','.join('?' for _ in fields)
            key='"site","case"' if 'site' in fields and 'case' in fields else (
                '"site","condition"' if 'site' in fields else '"condition"' if 'condition' in fields else '"case"')
            db.execute(f'CREATE TABLE "{table}" ({names}, PRIMARY KEY ({key}))')
            lines=[[None if row[k] is None else str(row[k]) for k in fields] for row in rows]
            db.executemany(f'INSERT INTO "{table}" VALUES ({values})',lines)
            require(db.execute(f'SELECT * FROM "{table}" ORDER BY rowid').fetchall()==list(map(tuple,lines)),
                    'index readback')
        db.commit()
        require(db.execute('PRAGMA integrity_check').fetchone()==('ok',),'integrity')
    finally:db.close()
    return sha(path)

def render(meta):
    by={r['case']:r for r in meta['groups']}
    lines=['# 低位同光轴双读出的离线巡检','',
           f"本批覆盖 {meta['sites']} 个原场地，重新积分 {meta['orders']} 单，回读 {meta['scans']:,} 次扫描。"
           "每单均从预热开始，首站读牌、原工单、导航、策略与原机几何保持一致。"
           "测距是合成观测，低位两路共用光路和几何，只有缺测掩码与消息时标可以不同。",'']
    if 'single_clear' in by:
        a=by['single_clear']
        lines.extend([f"**前方 121 束只在 A 路缺失一次时，净空误停从 {a['legacy_false']}/{a['n']} 降至 "
            f"{a['false_stop']}/{a['n']}，{a['complete']} 单完成全部巡检。** 对照为上轮同场地 empty。",''])
    if 'single_low' in by:
        a=by['single_low']
        lines.extend([f"低障突入时同样只让 A 路缺束，{a['occupied']}/{a['n']} 单以占用撤单，"
            f"按机身矩形包络复查有 {a['contact']} 单接触。上轮 glare 在缺测时已锁停，"
            "本次关注能否在维持制动的同时识别出障碍。",''])
    lines.extend(['|工况|工单|完巡|占用撤单|观察不足|旧帧锁停|净空误停|突入或故障基准至请求 ms|停车单最小余量 m|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for a in by.values():
        times='—' if a['min_delay_ms'] is None else f"{a['min_delay_ms']}–{a['max_delay_ms']}"
        gap='—' if a['min_m'] is None else f"{a['min_m']:.4f}"
        lines.append('|{case}|{n}|{complete}|{occupied}|{uncertain}|{stale}|{false_stop}|'.format(**a)+times+'|'+gap+'|')
    lines.extend(['','## 判据与复核','',
        '- 前移 0.40 m，低位离地 0.12 m，高位 0.45 m，1° 一束。量程加 0.05 m。'
        '缺束或被轮腿机身遮挡的方向不提供占用票。低位逐角取两路有效观测的并集，保留高位独立判断。'
        '短于地图预期超过 0.16 m 且距机身矩形不超过 0.31 m 的相邻两束才判占用。'
        '前方 ±60° 低位两路或高位任一方向无覆盖即锁停。跨位置、跨高度数据不能这样拼接。',
        '- clear 为净空，low 加入高 0.20 m 的低障。single 只让 A 缺前方 121 束，common 让 A、B 同时缺束。'
        'split_low 让两路分别失去前方偶数和奇数束。stale 让 A 复用前一拍及旧时标，B 保持正常。'
        '故障只注入一拍，出现后按原始扫描继续，锁停后禁止自动续行。',
        '- 每 100 ms 扫描，40 ms 后才交付判断。控制时钟间隔 20 ms，控制只使用观测和时间。'
        '净空工单沿用同场地假设突入时刻，故障实际发生在随后的首拍。表中时间包含等待首拍的时间。'
        '停车请求之后仍有制动距离。制动表的 peak_mm 是请求后的最大平面位移，final_ms 包含稳定确认时间。',
        '- 逐单复算关键拍机身与关节几何。逐帧解包三路观测，重算时标、占用、锁停首时刻，'
        '还原第 73 层的掩码后对全流比对摘要。实跑轨迹、日志、牌面及收据均与指定物理参考一致。'
        '完巡单与原始正常工单逐文件核对。停车单复核撤单前状态、控制、MIT、观测共同前缀和撤单后未重授。'
        '制动表的 base_contact 是原始路径叠加新障碍的几何交叠，仅作反事实参照。',
        '- 余量取全程 0.994 × 0.616 m 机身矩形对场景的最小保守间距，按 20 ms 状态间位置及最短航向插值，'
        '计入采样误差。净空误停和失效锁停均未计入完巡或占用检出。'
        'trajectory_ref 标出轨迹匹配来源，legacy_case 是单通道对照。split_low 的对照为无故障 low，'
        'stale 的上轮对照为整包过期。'])
    if 'split_low' in by:
        s=by['split_low']
        lines.extend(['',f"交错丢束时，A、B 单看各有 {s['primary_alarm']}、{s['secondary_alarm']} 单出现相邻占用束，"
                     f"融合后有 {s['occupied']} 单按占用停车。"])
    if meta['pressure']:
        lines.extend(['','## 首拍丢束压力回放','',
          '只比较低障与净空配对工单首次关键扫描。每个场地每档 512 个固定种子样本，仅在前方随机缺束。'
          '数字后缀为缺束百分比，shared 为两路共用随机掩码，independent 为独立随机掩码。'
          'lost_common 让前方全缺。silent_a 与 silent_common 将 A 或两路的观测都换成有效净空回波。'
          '各工况计数按这一拍的处置原因互斥分组。结果只到决策分歧处，没有把后续原轨迹当成新动作。','',
          '|条件|样本数|低障占用|低障锁停|低障放行|净空误停|','|---|---:|---:|---:|---:|---:|'])
        for r in meta['pressure']:
            lines.append('|{condition}|{n}|{detected}|{uncertain}|{release}|{false_stop}|'.format(**r))
        lines.extend(['','**两路同时返回带有效时标的错误净空仍会漏检。** 真实反光、共同遮挡和电气独立性均未测量。'
                      '本试验支持继续仿真比较，不能据此承诺真机效果。'])
    lines.extend(['','## 证据与复跑','',
        '原始记录按工况、normal、场地名加 _stable 分组。每单 rays.npz 的 ms 存三路采样时标，'
        'views 按 A、B、高位排列，接着为缺测和短回波两个位图，沿末轴按高位在前展开为 360 束。'
        '每单原始位图和轨迹摘要见[工单](工单.csv)。[分组](分组.csv)和[汇总](汇总.json)含筛查结果。'])
    if meta['stops']:lines.append('停车单另见[制动](制动.csv)。')
    if meta['pressure']:lines.append('首拍回放另见[压力明细](压力.csv)和[压力分组](压力分组.csv)。')
    lines.extend(['','在工程根目录、已有 p30-sim2sim 环境执行。单场可把第一行命令末尾的 all all 改成 P41 clear。','',
        '```bash','export PYTHONPATH=Tools/p30w_motion:Tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1',
        'python -B -m s2r_firstdiv.red_patrol 新目录 16 all all',
        'python -B -m s2r_firstdiv.red_report 新目录 8',
        'python -B -m s2r_firstdiv.red_report 新目录 8 --verify','```',''])
    return '\n'.join(lines)

def build(root,rows,brakes,trials):
    folder=root/'正式'
    folder.mkdir()
    groups=totals(rows,brakes)
    sensitivity=pressure(trials)
    tables=[('工单',rows),('制动',brakes),('分组',groups),('压力',trials),('压力分组',sensitivity)]
    for name,data in tables:
        if data:dump(folder/(name+'.csv'),data)
    meta=dict(offline=True,hardware=False,parent=PARENT,sites=len({r['site'] for r in rows}),
              orders=len(rows),scans=sum(int(r['frames']) for r in rows),stops=len(brakes),
              groups=groups,pressure=sensitivity,sqlite_sha256=index(root/'复核.sqlite3',tables))
    (folder/'汇总.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (folder/'报告.md').write_text(render(meta))
    for path in folder.iterdir():b.inspect_sim(path)
    return meta

def run(root,workers=8,verify=False):
    require(1<=workers<=16,'workers')
    root=Path(root)
    if not verify:require(not (root/'正式').exists() and not (root/'复核.sqlite3').exists(),'already exported')
    rows,brakes,trials=audit(root/'实跑',workers)
    with TemporaryDirectory(dir=root) as d:
        dest=Path(d)
        meta=build(dest,rows,brakes,trials)
        if verify:
            def hashes(p):return {f.name:sha(f) for f in [p/'复核.sqlite3',*(p/'正式').iterdir()]}
            require(hashes(dest)==hashes(root),'output changed')
        else:
            for name in ('复核.sqlite3','正式'):(dest/name).rename(root/name)
    print('verified' if verify else 'built',meta['orders'],meta['scans'],meta['stops'],meta['sqlite_sha256'])

if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('workers',type=int,default=8,nargs='?')
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    run(args.root,args.workers,args.verify)
