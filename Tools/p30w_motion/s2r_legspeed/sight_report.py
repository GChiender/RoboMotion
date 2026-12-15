"""Check all scans, traces and source receipts. Export selected orders or verify their checksums."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sqlite3
from s2r_impact.archive_local import b
from s2r_firstdiv.red_report import ordered
from .sight_patrol import CASES, PARENT, PIN, inputs, stamp, require, sha, read, dump
from .sight_audit import references, REF, check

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
    jobs=[(folder,p,r,stopped.get((r['site'],r['case'])),refs[r['site'],REF[r['case']]])
          for p,r in zip(tasks,records,strict=True)]
    with ProcessPoolExecutor(min(workers,len(jobs))) as pool:
        results=[]
        for i,item in enumerate(pool.map(check,jobs),1):
            results.append(item)
            if i%34==0:print('audited',i,flush=True)
    rows=[r for r,_,_ in results]
    risk=[x for _,x,_ in results if x]
    fields=[row for _,_,group in results for row in group]
    return rows,brakes,risk,fields

def totals(rows,brakes):
    groups=[]
    for case in CASES:
        arm=[r for r in rows if r['case']==case]
        if not arm:continue
        stops=[r for r in brakes if r['case']==case]
        reasons=Counter(r['reason'] for r in arm)
        delays=[int(r['world_ms']) for r in stops]
        groups.append(dict(case=case,n=len(arm),complete=sum(r['outcome']=='complete' for r in arm),
          occupied=reasons['occupied'],uncertain=reasons['uncertain'],stale=reasons['stale'],missing=reasons['missing'],
          initial_occupied=sum(r['first']=='occupied' for r in arm),
          side_hits=sum(r['c_hit'] for r in arm),
          first_release=sum(r['hazard']=='1' and r['first']=='clear' for r in arm),
          previous_release=sum(r['hazard']=='1' and r['old_first']=='clear' for r in arm),
          false_stop=sum(r['hazard']=='0' and r['stop_ms']!='-1' for r in arm),
          valid_stop=sum(int(r['safe']) for r in stops),contact=sum(int(r['contact']) for r in stops),
          original_overlap=sum(int(r['base_contact']) for r in stops),
          same_trace=sum(r['same_trace'] for r in arm),
          min_delay_ms=min(delays,default=None),max_delay_ms=max(delays,default=None),
          min_m=min((float(r['min_m']) for r in stops),default=None),
          max_mm=max((float(r['peak_mm']) for r in stops),default=None),
          max_final_ms=max((int(r['final_ms']) for r in stops),default=None)))
    return groups

def index(path,tables):
    db=sqlite3.connect(path)
    try:
        for table,rows,keys in tables:
            if not rows:continue
            fields=list(rows[0])
            values=','.join('?' for _ in fields)
            names=','.join('"'+k+'" '+('TEXT' if isinstance(rows[0][k],str) else 'NUMERIC') for k in fields)
            primary=','.join('"'+k+'"' for k in keys)
            db.execute(f'CREATE TABLE "{table}" ({names},PRIMARY KEY ({primary}))')
            rows0=[tuple(r[k] for k in fields) for r in rows]
            db.executemany(f'INSERT INTO "{table}" VALUES ({values})',rows0)
            stored=db.execute(f'SELECT * FROM "{table}" ORDER BY rowid').fetchall()
            require(stored==rows0,'index readback')
        db.commit()
        require(db.execute('PRAGMA integrity_check').fetchone()==('ok',),'sqlite')
    finally:db.close()
    return sha(path)

def render(meta):
    by={r['case']:r for r in meta['groups']}
    lines=['# 独立前左视角对低障漏报的影响','',
        f"本次用 {meta['sites']} 个既有场地重新积分 {meta['orders']} 单。"
        f"按保存的机身与关节状态重新投射并核对 {meta['scans']:,} 拍观测。"
        "全部是离线仿真，复用开发场地和同一套几何模型。",'']
    if 'silent_low' in by:
        s=by['silent_low']
        lines.extend([f"**低位 A、B 持续误报净空时，新增 C 在首拍发现占用并触发制动 {s['initial_occupied']}/{s['n']} 单。** "
             f"只看原三路时有 {s['previous_release']} 单会在首拍放行。新增视角的物理轨迹中有 {s['same_trace']} 单"
             "与上一轮传感器正常时的低障制动轨迹完全相同。",''])
    if 'common_low' in by:
        c=by['common_low']
        lines.extend([f"**C 也给出一拍有效假净空时，仍误放 {c['first_release']}/{c['n']} 单。** "
            f"下一拍 C 恢复，最终有 {c['occupied']} 单按占用停车。首拍未检出单独保留。",''])
    lines.extend(['|工况|工单|完巡|首拍占用|首拍低障误放|最终占用停车|缺测或旧帧锁停|接触|请求时间 ms|最小余量 m|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for r in by.values():
        reason=r['missing']+r['uncertain']+r['stale']
        span='—' if r['min_delay_ms'] is None else f"{r['min_delay_ms']}–{r['max_delay_ms']}"
        gap='—' if r['min_m'] is None else f"{r['min_m']:.4f}"
        lines.append('|{case}|{n}|{complete}|{initial_occupied}|{first_release}|{occupied}|'.format(**r)
                     +str(reason)+'|'+str(r['contact'])+'|'+span+'|'+gap+'|')
    lines.extend(['','## 观测和制动','',
        '- clear 为净空，low 为 20 cm 低障且传感器正常。silent_low、missing_low、blind_low、stale、common_low 中，'
        '低位 A、B 在障碍出现后都持续收到背景回波。C 分别正常、缺首包、前方缺束一拍、返回上一包及旧时标、'
        '首拍也收到背景回波。missing_clear 在净空时丢失 C 首包，用于量化保守误停。所有故障时刻只由仿真器设置。',
        '- A、B 同位置，前移 0.40 m、离地 0.12 m。C 同高，前移 0.40 m、再向左移 0.16 m，'
        '按各自的光心和地图预期量程判断。原高位 H 离地 0.45 m，无法直接观测 0.20 m 低障。'
        '水平扫描每圈 360 束，重投影 35 个机身与轮腿碰撞体。量程高估 0.05 m。'
        '先在各视点内部检查相邻两束，只有同光轴 A、B 可以逐束互补。'
        '回波短于地图预期超过 0.16 m 且距机身矩形不超过 0.31 m 才投占用票。',
        '- A/B 合并后及高位 H 要求前方 ±60° 完整，前左 C 要求前向半圈 ±90° 完整。任一必需方向缺束或被挡就锁停。缺包、过期、占用也锁停，'
        '恢复后禁止自动续行。每 100 ms 扫描，40 ms 后交付，控制周期 20 ms。'
        '请求时间自障碍出现或配对净空基准时刻起算，包含等待首拍。共同误报工况另多等一拍。'
        '表中接触与余量只统计停车路径。对 0.994 × 0.616 m 机身矩形做连续扫掠，'
        '按相邻记录线性插值位置和最短航向，最小余量取计入采样误差后的下界。',
        '- 原工单的首站牌面、收据和物理仿真前缀逐单核对。停车后核验撤单、稳定和无重授。'
        'legacy_case 指向第 74 层的物理参考，same_trace 比较轨迹摘要，same_log 比较含停车原因的日志。'
        '同一停车时刻可以因为原因不同而日志不同。共同误报后延迟通知会产生另一条轨迹。'
        '工单 capture_ms 代表首个可测拍，decision_capture_ms 和制动表 capture_ms 对应实际停车依据拍。'])
    if 'missing_clear' in by:
        s=by['missing_clear']
        lines.extend(['',f"若净空时缺一帧 C，{s['false_stop']}/{s['n']} 单会保守误停。"
                      "在没有另一个可靠视点时，本次没有让系统忽略该缺帧。"])
    if meta['risk']:
        r=meta['risk']
        lines.extend(['','## 持续共同误报的边界','',
            f"若 A、B、C 持续以有效时标报告空场背景，高位 H 又看不到低障，四路观测与正常空场相同。"
            f"在 {r['n']} 条正常轨迹上叠加同一个低障，{r['overlap']} 条会发生机身包络交叠。"])
        if r['overlap']:
            lines.extend(['',f"从障碍出现算起，最早观察到交叠的路径是 {r['site']}，"
                f"在 {r['lower_ms']} ms 仍能证明正间距，到 {r['upper_ms']} ms 已能观察到交叠。"
                "这里沿用正常轨迹到几何分歧点，未模拟碰撞后的运动，不推算最后安全停车时间。"])
    if meta['views']:
        lines.extend(['','## 视场边界','',
            '取 A、B 误报的关键首拍，裁掉 C 的部分方位，对比要求 ±60° 和 ±90° 完整的两种判据。'
            '只重算该拍的处置，不延伸到另一条运动轨迹。角度以各自视点朝向为零点。','',
            '|C 可用半角|旧判据占用|旧判据等待|旧判据误放|现判据占用|现判据等待|现判据误放|','|---:|---:|---:|---:|---:|---:|---:|'])
        for r in meta['views']:
            lines.append('|±{half_deg}°|{old_hit}|{old_wait}|{old_release}|{occupied}|{uncertain}|{clear}|'.format(**r))
        if any(r['old_release'] for r in meta['views']):
            lines.extend(['','首版 P116 的低障回波在 −66° 至 −60°，裁到 ±60° 后仅剩一束，'
                        '不足两束且未触发旧版缺测条件。该漏报促使本轮将 C 的必需覆盖扩至 ±90°。'
                        '新条件在 ±75° 时也锁停，代价是放弃部分本来可见的回波。此项调整已看过开发场地。'])
    lines.extend(['','## 证据与限制','',
        'C 的独立性只限于模拟光路和指定回波故障。两视角仍共享地图、姿态估计、时钟、几何近似和判据。'
        '本组没有证实实际设备视场、传感器独立性、反射率、采样延迟或防撞能力。'
        '上一轮与此轮复用了同一批场地，不能计算实机失效率。','',
        '每单 rays.npz 的 ms 数组依次存 A、B、H、C 的采样时标，−1 表示没有收到。views 沿末轴按高位在前展开，'
        '每路两行分别表示缺束与短回波。请用[工单](工单.csv)、[分组](分组.csv)和[汇总](汇总.json)复核。'])
    if meta['stops']:lines.append('停车单见[制动](制动.csv)。')
    if meta['risk']:lines.append('持续故障的几何核对见[持续共错](持续共错.csv)。')
    if meta['views']:lines.append('关键拍裁剪见[视场](视场.csv)。')
    lines.extend(['','工程根目录下的 p30-sim2sim 环境可按以下方式重跑。单工单可将 all all 换成 P41 clear。','',
        '```bash','export PYTHONPATH=Tools/p30w_motion:Tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1',
        'python -B -m s2r_legspeed.sight_patrol 新目录 14 all all',
        'python -B -m s2r_legspeed.sight_report 新目录 12',
        'python -B -m s2r_legspeed.sight_report 新目录 12 --verify','```',''])
    return '\n'.join(lines)

def build(root,rows,brakes,risk,fields):
    folder=root/'正式'
    folder.mkdir()
    groups=totals(rows,brakes)
    summary=[]
    for width in sorted({r['half_deg'] for r in fields}):
        counts=Counter(r['decision'] for r in fields if r['half_deg']==width)
        legacy=Counter(r['legacy'] for r in fields if r['half_deg']==width)
        summary.append(dict(half_deg=width,occupied=counts['occupied'],uncertain=counts['uncertain'],
                            clear=counts['clear'],old_hit=legacy['occupied'],old_wait=legacy['uncertain'],
                            old_release=legacy['clear']))
    analysis=None
    if risk:
        collisions=[x for x in risk if x['first_overlap_ms'] is not None]
        analysis=dict(n=len(risk),overlap=len(collisions))
        if collisions:
            first=min(collisions,key=lambda r:r['first_overlap_ms'])
            analysis.update(site=first['site'],lower_ms=first['last_safe_ms'],upper_ms=first['first_overlap_ms'])
    tables=[('工单',rows,('site','case')),('制动',brakes,('site','case')),('分组',groups,('case',)),
            ('持续共错',risk,('site',)),('视场',fields,('site','half_deg'))]
    for name,data,keys in tables:
        if data:dump(folder/(name+'.csv'),data)
    meta=dict(offline=True,hardware=False,parent=PARENT,baseline=PIN,sites=len({r['site'] for r in rows}),
              orders=len(rows),scans=sum(int(r['frames']) for r in rows),stops=len(brakes),
              groups=groups,risk=analysis,views=summary,sqlite_sha256=index(root/'复核.sqlite3',tables))
    (folder/'汇总.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (folder/'报告.md').write_text(render(meta))
    for path in folder.iterdir():b.inspect_sim(path)
    return meta

def run(root,workers=8,verify=False):
    require(1<=workers<=14,'workers')
    root=Path(root)
    if not verify:require(not (root/'正式').exists() and not (root/'复核.sqlite3').exists(),'already exported')
    rows,brakes,risk,fields=audit(root/'实跑',workers)
    with TemporaryDirectory(dir=root) as d:
        dest=Path(d)
        meta=build(dest,rows,brakes,risk,fields)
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
