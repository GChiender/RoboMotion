"""Replay frozen layer 66 route ledgers with a new independent footprint audit."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from math import atan2, dist
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import json

from .clear import audit, GUARD, SWEEP_M, RADIUS

BASE = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_endtour'
ATLAS = BASE/'atlas/正式'
PANEL = BASE/'main/三十类'
MODES = ('normal','detour','blocked','isolated','reject')
FILES = {
    'atlas/正式/几何.json': '83ca14d5296a9a4bcbcd70303c2ddedb907a89adfcc9b6806cbce592e94281ac',
    'atlas/正式/预案.json': '732d8330255a19dbbf4a86e53d275374dcee1e379dc983f143d1e0d56ebd2ea7',
    'atlas/正式/路径.csv': 'e2641143e27b4249ce77f006e7a1e3ef1e7588ced5f7d74df39c553bf69fcc47',
    'atlas/正式/场景.csv': 'b3570202f45fbe276461a4366dd487e044c4abf314687477c1b9b05624978f12',
    'atlas/正式/任务.csv': 'c2fae53370ff67feed79a4b8aba5bda3a346142d9b6f46b2a8970ed1b6e55d21',
    'main/三十类/布局.csv': 'e7e448b8171bc3ce8afe12cee45caa3b35cc2ce8f5963cd8e7fd5eddc4a451ee',
    'main/三十类/路径.csv': '934ca1017f8c1c95ef63564c884c5975a8ea05ee0f20b11c35a0d390a22ac7ba',
    'main/三十类/任务.csv': 'ee54ad712997f505c47b98de7a57ad3cdc8edb99a470777020795c58731cc69d',
}


def require(test, message):
    if not test:
        raise ValueError(message)


def reconstruct(start, records, mode):
    """Use every phase-zero, leg-zero part up to arrival to locate the fault."""
    require(mode in MODES, 'unknown mode')
    path = [(*start,0.)]
    active = 0 if mode == 'reject' else None
    for line in records:
        p, q = (float(line['x']),float(line['y'])),(float(line['u']),float(line['v']))
        require(dist(path[-1][:2],p)<1e-10 and dist(p,q)>0, 'discontinuous segment')
        heading = atan2(q[1]-p[1], q[0]-p[0])
        path.extend([(*p,heading),(*q,heading)])
        if mode not in ('normal','reject') and int(line['phase']) == int(line['leg']) == 0:
            active = len(path)-1
    require(mode == 'normal' or active is not None, 'missing first station')
    return path, active


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def inputs():
    for name,value in FILES.items():
        require(sha256((BASE/name).read_bytes()).hexdigest() == value, name+' changed')
    geometry = json.loads((ATLAS/'几何.json').read_text())
    plans = json.loads((ATLAS/'预案.json').read_text())
    panel = read(PANEL/'布局.csv')
    chosen = {r['site'] for r in panel}
    require(len(chosen) == len(panel) == len({r['family'] for r in panel}) == 30, 'panel')
    maps, tasks, lines = [read(ATLAS/(k+'.csv')) for k in ('场景','任务','路径')]
    for full,subset,cols in ((maps, panel, ['site']), (tasks, read(PANEL/'任务.csv'), ['site','mode']),
            (lines, read(PANEL/'路径.csv'), ['site','mode','phase','leg','part'])):
        def index(table):
            return {tuple(row[k] for k in cols):row for row in table}
        keep = [r for r in full if r['site'] in chosen]
        require(len(keep)==len(subset)==len(index(subset)) and index(keep)==index(subset), 'panel mismatch')
    require(len(maps)==len(geometry)==532 and len({m['family'] for m in maps})==123, 'maps')
    log = {(r['site'],r['mode']):r for r in tasks}
    route = defaultdict(list)
    for line in lines:
        route[line['site'],line['mode']].append(line)
    require(len(log)==len(tasks)==2660 and set(route)<=set(log), 'tasks')
    for m in maps:
        site = m['site']
        yield (site, m['family'], int(site in chosen), geometry[site], plans[site],
               [(log[site,k],route[site,k]) for k in MODES])


def one(payload):
    site, family, selected, scene, plan, jobs = payload
    rows = []
    old = jobs[0][1]
    for job,lines in jobs:
        mode = job['mode']
        extra = plan[mode]['extra']
        require(len(lines)==int(job['segments']), 'missing path')
        actual, trigger = reconstruct(scene['start'], lines, mode)
        for trial in ('recorded',) if mode == 'normal' else ('recorded','stale'):
            if trial == 'recorded':
                path,at = actual,trigger
            else:
                path,at = reconstruct(scene['start'], old, mode)
                require(at==trigger and actual[:at+1]==path[:at+1], 'different start')
            result = audit(scene, extra, path, at)
            require(result['lower_m']<=result['sampled_m']<=result['lower_m']+SWEEP_M/2+GUARD*2,
                    'bound width')
            # Previous-layer centreline thresholds apply only to the traversed
            # segments. The initial position and activation instant are audited
            # separately when there is no subsequent leg.
            if trial=='recorded' and lines:
                envelope = min(float(r['body_clear']) for r in lines)
                require(result['sampled_m'] >= min(envelope,.8-RADIUS)-1e-9, 'circle bound')
            state = 'clear' if result['safe'] else 'touch' if result['contact'] else 'unknown'
            rows.append(dict(site=site,family=family,panel=selected,mode=mode,trial=trial,
                    source_outcome=job['outcome'],segments=(len(path)-1)//2,poses=len(path),
                    extra_start=-1 if at is None else at,added=len(extra),state=state,
                    **{k:int(v) if isinstance(v,bool) else v for k,v in result.items()}))
    return rows


def summary(rows,group,trial,mode):
    low=min(rows,key=lambda r:r['lower_m'])
    return dict(group=group,trial=trial,mode=mode,maps=len(rows),families=len({r['family'] for r in rows}),
                clear=sum(r['safe'] for r in rows),touch=sum(r['contact'] for r in rows),
                unresolved=sum(r['state']=='unknown' for r in rows),substeps=sum(r['substeps'] for r in rows),
                worst_site=low['site'],lower_m=low['lower_m'],sampled_m=low['sampled_m'],
                obstacle=low['obstacle'],row=low['row'])


def save(dest, key, rows):
    with (dest/(key+'.csv')).open('x',encoding='utf-8-sig',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def run(dest):
    payloads = list(inputs())
    with ProcessPoolExecutor(4) as pool:
        detail=[item for rows in pool.map(one,payloads,chunksize=4) for item in rows]
    require(len(detail)==532*9,'coverage')
    table=[]
    for group in ('all','panel'):
        part=[r for r in detail if group=='all' or r['panel']]
        for trial in ('recorded','stale'):
            rows=[r for r in part if r['trial']==trial]
            for mode in MODES:
                selected=[r for r in rows if r['mode']==mode]
                if selected:
                    table.append(summary(selected,group,trial,mode))
    controlled,blind = [[r for r in detail if r['trial']==t] for t in ('recorded','stale')]
    total = dict(checked=len(controlled),clear=sum(r['safe'] for r in controlled),
                 touched=sum(r['contact'] for r in controlled),
                 worst_lower_m=min(r['lower_m'] for r in controlled),
                 substeps=sum(r['substeps'] for r in controlled),blind=len(blind),
                 blind_contacts=sum(r['contact'] for r in blind),
                 blind_with_extra=sum(r['contact'] and r['obstacle'].startswith('extra:') for r in blind),
                 blind_substeps=sum(r['substeps'] for r in blind),max_motion_m=SWEEP_M,
                 guard_m=GUARD,planar_only=True,physics=False,independent=False,hardware=False,
                 new_maps=0,source_sha256=FILES)
    dest.mkdir()
    save(dest,'逐单扫掠',detail)
    save(dest,'分组扫掠',table)
    (dest/'审计.json').write_text(json.dumps(total,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    (dest/'报告.md').write_text(report(total,table))
    return {k:v for k,v in total.items() if k!='source_sha256'}


def report(total,table):
    notes = f"""# 受阻巡检 · 机身扫掠几何复核

沿用第 66 层的 123 类 532 张图和 5 类处置。原路径 {total['checked']:,} 单中，{total['clear']:,} 单的整段插值有正净距下界，{total['touched']} 单采样触碰。全组最小下界 {total['worst_lower_m']:.6f} m。计入原地转动、停在新增障碍旁以及拒绝出发时的静止位，共 {total['substeps']:,} 个姿态采样，图层切换时分别核对左右两侧。

同一批图的人为失效对照在首站继续沿原路径巡检，出发已受阻的对照也忽略拒绝。{total['blind']:,} 个对照中 {total['blind_contacts']:,} 个出现采样触碰，{total['blind_with_extra']:,} 个最差点为新增障碍。场景设计故意把障碍放在旧路线上，不能从这一比例推算现场事故率或算法泛化率。对照全程穿越虚拟障碍，没有接触反力。

## 三十类子集

原 30 类名单中的布局、任务和路径明细逐字段与主表一致。下表每行 30 单，已包括在上面的合计中。下界与采样值取同一最不利任务，负值代表投影重叠或下界无法排除重叠。拒绝出发只判静止位，停住及提前返航不计作巡检完成。

|路线|场景|正下界|采样触碰|待定|最不利图|下界 m|采样 m|
|---|---|---:|---:|---:|---|---:|---:|
"""
    names = dict(recorded='原处置',stale='盲走旧路',normal='正常',detour='临时障碍',
                 blocked='站点封闭',isolated='隔断返航',reject='出发受阻')
    for r in table:
        if r['group']=='panel':
            notes += (f"|{names[r['trial']]}|{names[r['mode']]}|{r['clear']}|{r['touch']}|{r['unresolved']}"
                      f"|{r['worst_site']}|{r['lower_m']:.6f}|{r['sampled_m']:.6f}|\n")
    return notes+"""
## 算法与边界

开场朝地图 +x，沿冻结路径逐段先绕机身中心转向再直行。新增盒从原任务首个目标的末段终点启用，拒绝出发时从第 0 行启用。无新增以 −1 记录。坐标单位米，偏航按最短角插值。采样最小值对应的障碍索引和行号从 0 开始，插值位置用所在区间左行号。

机身取第 66 层 0.994 × 0.616 m 居中矩形。平面有向矩形相对轴对齐实心盒，分离时取双向顶点到边的最小距离，重叠时用分离轴求最小平移深度并取负。墙按半平面。中心平移量加外接半径乘转角给出最远角点的运动上界。每小段上界 ≤ 4 mm，任意时刻的支撑函数到较近采样端点的变化 ≤ 2 mm。按固定几何区间最小采样值扣除本区间半段上界和 1e−10 m 数值保护，再取全程最小值。采样触碰阈值为 1e−10 m。下界不正且无采样触碰的任务归入待定。

历史路线和假设朝向只用于离线平面几何复核。没有在此处重新执行调度、运动动力学、视觉或真机控制。腿轮伸展、定位偏差、负载、倾斜、路径外扰及采样间未知轨迹均未覆盖。结论不能作为真机放行依据。
"""


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('path',type=Path)
    args=parser.parse_args()
    if args.verify:
        with TemporaryDirectory(dir=args.path.parent) as tmp:
            regenerated = Path(tmp)/'replay'
            print(run(regenerated))
            require({p.name:p.read_bytes() for p in regenerated.iterdir()}==
                    {p.name:p.read_bytes() for p in args.path.iterdir()}, 'replay mismatch')
    else:
        print(run(args.path))
