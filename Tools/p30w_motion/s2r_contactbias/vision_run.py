"""Build the local, independently reproducible post-commit sensor audit."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import closing
import sqlite3,json
from s2r_impact.archive_local import b
from .vision_matrix import matrix
from .vision_trigger import HOME,dump,require,sha

NAMES=('工单来源','工况','触发时刻','时相压力','空间压力','分组')
TAGS=('sites','trials','markers','phases','offsets','summary')
EXPECTED=(34,7378,170,13600,3400,217)
DB='索引.sqlite3'
PREVIEW='aefe01b45d82017f7d8fc253a0fe1c10597851a08364df7f4cb066cd464188e9'

def catalogue(path,tables):
    with closing(sqlite3.connect(path)) as db,db:
        for tag,rows in zip(TAGS,tables,strict=True):
            fields=[]
            for k,v in rows[0].items():
                kind={int:' INTEGER',str:' TEXT',float:' REAL'}[type(v)]
                if k.endswith('_ms') or k in ('ray_count','baseline_ticks'):kind=' INTEGER'
                if k=='close_gap_m':kind=' REAL'
                fields.append(('scenario' if k=='case' else k)+kind)
            require(all(list(r)==list(rows[0]) for r in rows),'schema')
            db.execute(f'CREATE TABLE {tag} ('+','.join(fields)+')')
            db.executemany(f'INSERT INTO {tag} VALUES ('+','.join('?'*len(fields))+')',
                           (tuple(r.values()) for r in rows))
        db.executescript("""
        CREATE UNIQUE INDEX uq_site ON sites(site);
        CREATE UNIQUE INDEX uq_trial ON trials(site,scenario,method);
        CREATE UNIQUE INDEX uq_mark ON markers(site,scenario);
        CREATE UNIQUE INDEX uq_sum ON summary(scenario,method);
        CREATE UNIQUE INDEX uq_grid ON offsets(site,ix,iy);
        CREATE UNIQUE INDEX uq_time ON phases(site,phase,width);
        CREATE VIEW replay AS SELECT m.* FROM markers m JOIN trials t
          USING(site,scenario,stop_ms,reason,onset_ms) JOIN sites s USING(site,trace_sha)
          WHERE t.method='stagger' AND (t.capture_ms=m.capture_ms OR m.stop_ms<0);
        """)
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        require(db.execute('PRAGMA integrity_check').fetchall()==[('ok',)],'integrity')
        require(db.execute('SELECT COUNT(*),sum(stop_ms>=0) FROM replay').fetchone()==(170,136),'match')
        require(db.execute('SELECT SUM(restarts) FROM trials').fetchone()==(0,),'latch')
        require(db.execute('SELECT SUM(baseline_ticks) FROM sites').fetchone()==(85190,),'baseline')
        require(db.execute('SELECT SUM(single<0),SUM(sync<0),SUM(stagger<0) FROM phases').fetchone()
                ==(6460,6460,3060),'phase')
    return sha(path)

def report(by):
    lines=['|每项 34 场|单路|单路验时标|双路同步|双路错开|错开仅查转发|错开查重复像素|错开容差 2 ms|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for scenario,title in [
        ('second_close','主路与地图漏报'),('blink','两次曝光间持续 10 ms'),
        ('between','射线之间的固定细杆'),('relabeled','重贴接收标签，原计数停滞'),
        ('common_miss','地图和双路共同漏报'),('full_relabel','全部时标和计数一并更新'),
        ('healthy_static','静态逐帧相同'),('healthy_pair','静态两帧一组相同'),
        ('healthy_noise','静态加独立抖动'),('stuck_free','通畅但采集端冻结'),
        ('jitter1','曝光对时偏差 1 ms'),('jitter3','曝光对时偏差 3 ms'),
        ('loss_a','主路停流'),('loss_b','副路停流'),('late_close','副路有占用但超时')]:
        values=[str(by[scenario,k]['stopped']) for k in
                ('single','clock_a','sync','stagger','relay','pixels','tolerant')]
        lines.append('|'+title+'|'+'|'.join(values)+'|')
    return """# 第二视点与原始曝光计数能补上哪些漏报

**错开 10 ms 的副路能发现本轮 10 ms 短时突入和固定位置的细杆。** 主路与地图都漏报时，只有副路实际看见障碍才会补上。独立原始曝光计数能识别只更新转发时标的旧帧。当两路都输出可信的通畅假象，或曝光时标和计数也一起更新时，仍然漏报。建议继续保留异常撤回和重新审查，不凭帧差自动恢复。

## 回放与观测设计

重读并校验上一轮 34 条 normal 仿真工单、原首站图像、停稳记录和模拟定位。逐拍核对首站提交至下一站回执间的 85,190 次健康心跳和地图版次，静态通畅时双路时标检查没有额外撤回。干预从同一工单此前确定的近距离时刻独立分叉，每次只用该时刻和此前的定位安排场景。两拍预热、三拍挑战、三拍恢复信号均在本地模拟。没有使用分歧后原轨迹判定制动或恢复。

- A 在计划下一段折线两侧 0.8 m 内垂直测距，每 25 mm 一条射线。B 只补充中心 0.5 m 带，栅格横纵各错开 12.5 mm，斜视约 4.04°。高 z 米处的采样点相对地面横纵各偏移 0.05z 米，按首个可见箱体上沿或侧面投影成地面垂直深度。两路同为标高 3.6 m 的理想正交阵列，不模拟机身自身遮挡、材质、反射或真实网络。
- 每路每 20 ms 拍摄，交付预算各 20 ms。同步模式同时曝光。错开模式 B 晚 10 ms，计算仍每 20 ms 一次。只读取届时已交付的当前工单数据。错开的 B 即使在下次轮询前收到，单路预算超出 1 ms 仍撤回。地图变版、丢失定位、错序、身份错误、无效像素及缺帧同样撤回。任何一次撤回后不自动恢复，全部 7,378 个对照分支均未复用被撤回的许可。
- 传感器模拟器独占场景几何与扰动脚本。接收器只拿到测距像素、收包时刻、观测身份、时标、序号、地图版次和定位有效性。按原规则，高出地面至少 80 mm 判占用，±10 mm 内判通畅，其他情况等待。逐项挑战使用可重现的 ±5 mm 量化噪声或专门安排的重复帧。压力网格单独用无噪声投影隔离几何与时相。

## 下面是各条件下提出停车的工单数

"""+"\n".join(lines)+"""

第一列单路和错开仅查转发两项均核验转发标签和到达期限。验时标方案再要求原始设备曝光与独立帧号按已标定的起始偏移连续前进。像素对照检查完全重复的连续两帧。容差方案只放宽原始曝光时差，帧号仍严格检查。本次模拟假设对时关系已知，无法据此选取真机容差。静态通畅且计数正常的停车是误拒，设备停流、收到不完整数据或超时的停车属于预期等待。

上一轮的旧内容重贴时标在这里分成两种。若底层原始曝光与帧号仍旧，检查可拦截。若连底层字段也同步伪新，正常静止与错误重复可能给出相同证据。双路共同漏报与通畅加噪声对照逐像素相同。不能据此断言全部原有漏报都已解决。

## 时间与空间压力

[时相压力](时相压力.csv)在每场枚举 20 个出现相位和 1 至 20 ms 的持续时间。区间左闭右开，恰在曝光时出现算可见。13,600 例中，单路与同步双路各漏 6,460，错开后漏 3,060。持续至少 10 ms 的 7,480 例全部能被错开采样发现。短于 10 ms 仍有盲区。两路都可观测的已检出项，从出现到提出停车为 20 至 39 ms。只有 B 路能看到的另组工况可能需要 40 ms。

[空间压力](空间压力.csv)把高 1 m、截面 5 mm 见方的竖杆，在每个场地一个 25 mm 栅格内按 10 × 10 子格中心平移。3,400 例单路漏 3,264，仅平移第二路栅格漏 3,128，第二路仅斜视和斜视加平移都漏 1,700。斜视使更多侧面可见，仍有一半位置避开两路。不同构型独立重建各自的参考掩码，只有实际占用回波算检出。所有计数均为定向枚举，不估计场地事故概率。

## 提供给制动仿真的 170 条时间记录

[触发时刻](触发时刻.csv)沿用上轮首次移动后、当前朝向前方的 detour 障碍距机身矩形不超过 0.25 m 的定位时刻。本轮将仿真实体直接在该控制拍激活，solid_ms 等于 onset_ms。时间均为绝对仿真毫秒，stop_ms 指这拍下发动作前的撤回建议。仅四类共 136 行有建议。

|条件|相对触发时刻的曝光|提交停车建议|依据|
|---|---:|---:|---|
|second_close|10 ms|40 ms|主路漏报，副路看到实际占用|
|frozen|0 ms|20 ms|原始帧号与时标停滞|
|pause|0 ms|20 ms|主路应拍未拍|
|late_close|10 ms|40 ms|副路超期，按失效处理|
|common_miss|0 ms|未提出|双路共同漏报|

无实际曝光时 capture_ms 表示该次预期曝光时刻，未检出项以首个检查用曝光作时间参考。stop_ms 为 −1 时没有停车建议，不能当作已安全通过。这里只验证观测与建议，停车距离、接触和动力学由独立物理仿真给出。当前实机没有两路外站测距及其独立硬件计数凭据。

[场地](工单来源.csv) · [逐项明细](工况.csv) · [分组](分组.csv) · [复算信息](验证.json)
"""

def build(tmp):
    tables=matrix()
    require(tuple(map(len,tables))==EXPECTED,'coverage')
    sites,tests,markers,timing,geometry,summary=tables
    by={(r['case'],r['method']):r for r in summary}
    require(all(by[c,'stagger']['stopped']==n for c,n in
        [('second_close',34),('blink',34),('between',34),('relabeled',34),('full_relabel',0),
         ('common_miss',0),('healthy_static',0),('healthy_noise',0),('stuck_free',34)]),'limits')
    require([sum(r[k]<0 for r in geometry) for k in ('single','sync','stagger','shift','tilt')]==
            [3264,1700,1700,3128,1700],'space')
    require(all(r['stagger']>=0 for r in timing if r['width']>=10),'pulse')
    folder=tmp/'正式'
    folder.mkdir()
    for name,rows in zip(NAMES,tables,strict=True):dump(folder/(name+'.csv'),rows)
    require(sha(folder/'触发时刻.csv')==PREVIEW,'preview')
    details=dict(offline=True,hardware=False,simulated_depth=True,sites=len(sites),ticks=85190,
                 cases=len(tests),markers=len(markers),time_tests=len(timing),position_tests=len(geometry),
                 sqlite_sha256=catalogue(tmp/DB,tables))
    (folder/'验证.json').write_text(json.dumps(details,indent=2)+'\n')
    (folder/'报告.md').write_text(report(by))
    for p in folder.iterdir():b.inspect_sim(p)
    print(details)

def main():
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    with TemporaryDirectory(dir=HOME) as d:
        tmp=Path(d)
        build(tmp)
        if args.verify:
            def records(base):
                return {p.name:sha(p) for p in [base/DB,*(base/'正式').iterdir()]}
            require(records(tmp)==records(HOME),'reproduction')
        else:
            require(not (HOME/'正式').exists() and not (HOME/DB).exists(),'already sealed')
            for name in ('正式',DB):(tmp/name).rename(HOME/name)
    print('verified' if args.verify else 'built')

if __name__=='__main__':main()
