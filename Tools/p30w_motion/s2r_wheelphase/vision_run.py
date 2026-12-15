"""Build or independently recompute sealed offline tables and a local query index."""
from argparse import ArgumentParser
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from s2r_impact.archive_local import b
from .vision_trigger import HOME,dump,sha,require
from .vision_sim import matrix

NAMES=('场地','停车复核','逐拍','触发时刻','分组','相位扫描')
TAGS=('sites','trials','ticks','markers','groupset','phases')
INDEX='索引.sqlite3'
PREVIEW='11b41647ea2b24afb655786b2d8a715c0594e888724ff40abc122f870b3412ab'

def catalogue(path,tables):
    with closing(sqlite3.connect(path)) as db,db:
        for name,rows in zip(TAGS,tables,strict=True):
            fields=[('scenario' if k=='case' else k)+{int:' INTEGER',str:' TEXT',float:' REAL'}[type(v)]
                    for k,v in rows[0].items()]
            require(all(list(r)==list(rows[0]) for r in rows),'schema')
            db.execute(f'CREATE TABLE {name} ('+','.join(fields)+')')
            db.executemany(f'INSERT INTO {name} VALUES ('+','.join('?'*len(fields))+')',
                           (tuple(r.values()) for r in rows))
        db.executescript("""
          CREATE UNIQUE INDEX v_site ON sites(site);
          CREATE UNIQUE INDEX v_trial ON trials(site,scenario);
          CREATE UNIQUE INDEX v_mark ON markers(site,scenario);
          CREATE UNIQUE INDEX v_tick ON ticks(site,scenario,i);
          CREATE UNIQUE INDEX v_phase ON phases(site,phase_ms);
          CREATE VIEW replay AS SELECT m.* FROM markers m JOIN trials t
          USING(site,scenario,onset_ms,capture_ms,stop_ms,reason) JOIN sites s USING(site,trace_sha);
        """)
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        require(db.execute('PRAGMA integrity_check').fetchall()==[('ok',)],'integrity')
        require(db.execute('SELECT COUNT(*) FROM replay').fetchone()==(136,),'links')
        require(db.execute('SELECT COUNT(*), SUM(action="stop") FROM ticks').fetchone()==(36414,578),'stops')
        require(db.execute('SELECT COUNT(*), SUM(false_one),SUM(false_three),SUM(restarts) FROM trials')
                .fetchone()==(714,102,68,0),'reopen')
        require(db.execute('SELECT COUNT(*), MIN(latency_ms), MAX(latency_ms) FROM phases')
                .fetchone()==(680,20,39),'sweep')
    return sha(path)

def report(groups):
    lines=['|条件|建议停车|单帧会恢复|三帧会恢复|障碍仍在时单帧误恢复|障碍仍在时三帧误恢复|',
           '|---|---:|---:|---:|---:|---:|']
    for r in groups:
        lines.append('|{case}|{stops}|{one}|{three}|{false_one}|{false_three}|'.format(**r))
    return """# 首站提交后的连续复核

**建议每 20 ms 复核当前工单、地图和测距，首次异常即撤回该段许可。** 上一轮第 581 ms 突入的障碍此前能通过第 600 ms 提交。本轮 34 个场地都在第 620 ms 发出停车建议。它们仍经历了一个已提交的控制周期。此处没有执行制动，39 ms 是障碍出现至提出停车的间隔，无法代表刹停时间或距离。

## 同一时钟和证据边界

重读并核对上一轮封存的 34 条 normal 仿真记录、原首站 102 张牌面、收包日志和零速等待区间。每单从首站提交到第二站回执，原始指令与模拟定位逐拍相差 20 ms。原始无扰动分支覆盖 85,190 拍，没有额外撤回。其余各分支从同一个已检查前缀分叉，保留到首次事件检查时刻的传感记录及其前一拍已下发指令。第一条受影响的指令没有读入决策。逐拍表的第 0 行对应第一次检查，之后 1 秒的 50 行只注入独立合成信号验证状态转换，没有使用原轨迹后续运动，也没有假设停车成功。

沿用上轮模拟外站的 25 mm 垂直射线，用下一段计划的 0.8 m 走廊掩码提取静态底图。先去除旧 ±5 mm 抖动，再按工单及采样时刻为每个栅格生成新的 ±5 mm 噪声。这里只模拟地面和场地物体，不渲染机身自身的遮挡。每拍仅使用 20 ms 前曝光、本拍已交付的同工单测距图。任何不可测、非通畅、过期、身份不符、版本改变或模拟定位异常都撤回本段许可。额外信号恢复也不能复用旧许可。监视器只接收测距图、时标、版本与定位有效性。场地几何及脚本真值只用于注入和评分。无这类外站设备实测，未测网络与处理耗时。

## 136 个制动仿真入口

[触发时刻](触发时刻.csv)中各时刻均为原工单绝对仿真毫秒。commit_ms 为首站交接，move_ms 为上一拍已发平移指令首次达到 0.12 m/s 后的时刻。blind 发生在这一判据前，move_ms 留 −1。onset_ms 为布景变化，capture_ms 为首次可见曝光，stop_ms 为收到测距后、发该行指令前建议制动的时刻。

- blind 在提交前 19 ms 突入。moving 在 move_ms 后 1 ms 突入，occlusion 在同一障碍出现时让测距首帧全部不可测，随后注入错误通畅回波。close 等移动开始后，当前模拟定位下，前方障碍边缘距 0.994 × 0.616 m 有向机身矩形首次不超过 0.25 m，再过 1 ms 突入。34 场都触发，记录触发用的净距约 0.246 至 0.250 m。该几何只用于安排场景。
- 障碍沿用各场 detour 的 10 cm 见方、高 1 m 试块。四类都把事件放在上一曝光之后 1 ms，故每例建议延迟都是 39 ms。另对每场在 move_ms 起第 0 至 19 ms 逐毫秒改变持续突入时刻，共 680 项，[相位扫描](相位扫描.csv)显示建议延迟 20 至 39 ms。同毫秒变化先于曝光。若另行按 capture_ms 激活仿真实体，激活至建议只有 20 ms。以上均为定向安排，不能估计自然发生率。

## 误恢复与漏检

以下每行 34 条，单帧和三帧两列是撤回后若仅凭连续正常信号就恢复的对照。两者都忽略实际停止确认。实际候选在这一秒内保持撤回，自动恢复为零。是否应重新发起任务需要新的停稳与许可检查。

"""+"\n".join(lines)+"""

- loss 少一帧，outage 持续缺帧，late 首包迟 1 ms 即错过截止点。replica 重复旧时标，old_job 为错误工单，lost_pose 丢失一拍定位有效性。map_outage 持续缺少地图，stale_map 为过时心跳。map_reopen 在封闭后重新开放并增版，new_rev 为通断未变但版次改变。旧许可均不自动恢复。
- pulse 是持续 20 ms 的短障碍。one_clear 在持续占用中谎报一次通畅，lying_after 仅首帧报告占用，随后持续谎报通畅。加上 occlusion 后，单帧规则在这三类共误恢复 102 次，三帧规则仍有 68 次。撤回后第一拍和第三拍分别为 20、60 ms。
- joint_miss 让地图与测距共同漏报，blink 为持续 10 ms 且完全在两次曝光间的障碍，between 复用上轮处于射线间的 5 mm 细杆底图，relabeled 为同一张通畅帧贴上连续新时标并伴随地图漏报。共同漏报、细杆与重复贴标都持续存在。四组各 34 条均未能发现，撤回规则无从生效。

[场地与原始摘要](场地.csv) · [停车明细](停车复核.csv) · [逐拍检查](逐拍.csv) · [分组](分组.csv) · [复算与索引摘要](验证.json)
"""

def build(tmp):
    tables=matrix()
    sites,trials,ticks,markers,groups,sweep=tables
    folder=tmp/'正式'
    folder.mkdir()
    for name,rows in zip(NAMES,tables,strict=True):dump(folder/(name+'.csv'),rows)
    require(sha(folder/'触发时刻.csv')==PREVIEW,'timing mismatch')
    require(sum(x['baseline_ticks'] for x in sites)==85190,'normal')
    require(all(x['latency_ms'] in (-1,39) and x['first_check_ms']==x['prior_command_ms']+20
                for x in trials),'time')
    require(all(x['action']!='continue' for x in ticks if x['case'] not in ('blink','between','joint_miss','relabeled')),'resume')
    meta=dict(offline=True,simulated_range=True,sites=len(sites),base_ticks=85190,
              trials=len(trials),ticks=len(ticks),markers=len(markers),sweep=len(sweep),
              stops=sum(r['stops'] for r in groups),sqlite_sha256=catalogue(tmp/INDEX,tables))
    (folder/'报告.md').write_text(report(groups))
    (folder/'验证.json').write_text(json.dumps(meta,indent=2)+'\n')
    for p in folder.iterdir():b.inspect_sim(p)
    print(meta)

def main():
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    with TemporaryDirectory(dir=HOME) as d:
        tmp=Path(d)
        build(tmp)
        if args.verify:
            def records(base):
                return {p.name:sha(p) for p in [base/INDEX,*(base/'正式').iterdir()]}
            require(records(tmp)==records(HOME),'reproduction')
        else:
            require(not (HOME/'正式').exists() and not (HOME/INDEX).exists(),'already sealed')
            for name in ('正式',INDEX):(tmp/name).rename(HOME/name)
    print('verified' if args.verify else 'built')
if __name__=='__main__':main()
