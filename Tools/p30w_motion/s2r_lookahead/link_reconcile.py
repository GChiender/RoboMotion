"""Read-only, simulated recovery view. No commands, operator calls, resume or receipt writes."""
from contextlib import closing,redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

from . import link_check
from .link import q,CASES

HERE=q.ROOT/'unit_tests/task_p30w_s2r_lookahead/reconcile'
SOURCE=HERE.parent/'link/正式'
PIN='ae850c740144f61a19bfd5d236a922baeacf1788baf5a9f78acf41381e2214dc'
MAX_AGE=sys.modules['interlocks'].MAX_GAP_MS
JOBS=[s+'-'+c for s in q.SITES for c in CASES[1:]]


def design():
    inputs=[Path(__file__),HERE/'plan.md',Path(link_check.__file__),q.dispatch._AGENT/'interlocks.py']
    return dict(device=False,authorized=False,source_design_sha256=PIN,jobs=JOBS,max_age_ms=MAX_AGE,
                offline=True,inputs={f.name:q.sha(f) for f in inputs})


def restore(src,job,folder):
    """Recover original SQLite and the checkpoint independently captured before restart."""
    q.need(job in JOBS and q.sha(src/'设计.json')==PIN,'unsealed source')
    specs=json.loads((src/'设计.json').read_bytes())['bundles']
    (spec,)=[b for b in specs if b['job']==job]
    path=src/'轨迹'/(job+'.jsonl')
    q.need(not path.is_symlink() and spec['bundle_sha256']==q.sha(path),'archive identity')
    with path.open() as f:
        link_check.unpack(folder,job,map(json.loads,f))
    raw=folder/(job+'.json')
    q.need(q.sha(raw)==spec['raw_sha256'],'trace digest')
    return json.loads(raw.read_bytes()),folder/(job+'.db')


def closed(error):
    return dict(status='REVIEW',offline=True,permit=False,effects=[],resolved=False,
                cursor=None,pending=None,error=error)


def answer(db,key,t):
    row=db.execute('SELECT answer FROM events WHERE mission=? AND event=?',(key,'t'+str(t))).fetchone()
    q.need(row is not None,'identity')
    value=json.loads(row[0])
    q.need(value['mission']==key and value['event_id']==f't{t}' and value['t_ms']==t
           and value['offline'] is True,'identity')
    return value


def adapt(path,key,observation,now,checkpoint=None):
    """Return only a past unresolved identity. Even a matched record has no authority."""
    try:
        path=Path(path)
        if not path.is_file() or path.is_symlink():
            return closed('unreadable')
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
            # For restart frames use the sealed, historical checkpoint and only old
            # events. The session row now contains a later state and is off limits.
            if checkpoint is None:
                entry=db.execute('SELECT state,open FROM sessions WHERE mission=?',(key,)).fetchone()
                if not entry:
                    return closed('identity')
                q.need(entry[1]==1,'not_open')
                state=json.loads(entry[0])
            else:
                state=checkpoint
            q.need(state['key']==key and state['mission_id']+':P30W:1'==key and
                   state['robot']=='P30W' and state['revision']==1,'identity')
            guard=state['guard']
            ts=guard['last_ms']
            dup=observation['status']=='DUPLICATE'
            t=ts if dup else observation['ms']
            q.need(type(now)==type(ts)==type(t)==int and 0<=ts<=t<=now,'clock')
            if now-ts>MAX_AGE or now-t>MAX_AGE:
                return closed('stale')
            idx=state['cursor']
            pending=state['active']
            q.need(state['terminal'] is None and state['fault']==guard['fault']=='lost_connected'
                   and not state['cancel'] and 0<=idx<len(state['route']) and state['epoch']==0
                   and pending==f'{key}:0:{idx}' and state['queue']==state['route'][idx:],'checkpoint')
            q.need(observation['permit'] is False and observation['complete'] is False,'bad_authority')
            if dup:
                q.need(checkpoint is not None and observation['reason']=='replay'
                       and observation['action_id'] in (None,pending) and not observation['effects'],'duplicate')
            else:
                q.need(observation['index']==idx and observation['action']==state['route'][idx]
                       and observation['action_id'] in (None,pending) and observation['done'] is False
                       and observation['stopped'] is True and observation['observations']['connected'] is True
                       and observation['status']=='REVIEW' and observation['reason']=='lost_connected'
                       and observation['effects']==['STOP','ALERT'],'review')
            q.need(0<=state['started_ms']<ts,'clock')
            accepted=answer(db,key,state['started_ms'])
            q.need(accepted['status']=='ACCEPTED' and accepted['cursor']==idx
                   and accepted['action']==state['route'][idx] and accepted['action_id']==pending,'action')
            for frame in (ts,t):
                item=answer(db,key,frame)
                q.need(item['cursor']==idx and item['status']=='REVIEW' and item['reason']=='lost_connected'
                       and item['effects']==['STOP','ALERT'] and 'feedback' not in item
                       and 'action_id' not in item,'release')
            return dict(closed(''),resolved=True,cursor=idx,pending=pending,
                        age_ms=now-t,checkpoint_age_ms=now-ts)
    except (OSError,sqlite3.Error):
        return closed('unreadable')
    except (KeyError,TypeError,ValueError,IndexError,OverflowError):
        return closed('inconsistent')


def run_one(src,job):
    site,case=job.split('-')
    base=dict(site=site,case=case)
    with tempfile.TemporaryDirectory() as temp:
        data,db=restore(src,job,Path(temp))
        before=q.sha(db)
        key=job+':P30W:1'
        event=data['result']['trigger_ms']+4000
        previous=data['checkpoint']
        fresh=data['events'][event//200]
        final=data['events'][-1]
        now=final['ms']
        expected=len(data['receipts'])
        pending=key+':0:'+str(expected)
        raw=data['duplicate']
        duplicate=adapt(db,key,raw,event,previous)
        first=adapt(db,key,fresh,event,previous)
        last=adapt(db,key,final,now)
        probes=dict(stale=adapt(db,key,final,now+MAX_AGE+1),
                    unreadable=adapt(db.with_suffix('.json'),key,final,now),
                    identity=adapt(db,key+'x',final,now))
        def locked(r):
            return r['status']=='REVIEW' and not r['effects'] and not r['permit']
        def matches(r):
            return locked(r) and r['resolved'] and r['cursor']==expected and r['pending']==pending
        row=dict(base,verified=all(matches(r) for r in (duplicate,first,last)),status=last['status'],
                 expected_cursor=expected,expected_pending=pending,adapter_cursor=raw['index'],
                 adapter_action_id=fresh['action_id'],duplicate_cursor=duplicate['cursor'],
                 duplicate_pending=duplicate['pending'],fresh_cursor=first['cursor'],fresh_pending=first['pending'],
                 final_cursor=last['cursor'],final_pending=last['pending'],restart_ms=event,final_ms=now,
                 permits=sum(r['permit'] for r in (duplicate,first,last)),effects=sum(len(r['effects']) for r in (duplicate,first,last)),
                 source_sha256=q.sha(db),device=False,authorized=False)
        invalid=[]
        for name,result in probes.items():
            ok=locked(result) and not result['resolved'] and result['cursor'] is None and result['pending'] is None
            invalid.append(dict(base,probe=name,verified=ok and result['error']==name,**result))
        q.need(q.sha(db)==before,'database changed')
        return row,invalid


def batch(src,dest):
    with redirect_stdout(io.StringIO()):
        link_check.verify(src)
    cfg=design()
    dest.mkdir()
    link_check.save(dest/'设计.json',cfg)
    rows=[]
    probes=[]
    for job in JOBS:
        row,negative=run_one(src,job)
        rows.append(row)
        probes.extend(negative)
    q.need(cfg==design(),'input drift')
    link_check.write(dest/'复核.csv',rows)
    link_check.write(dest/'拒绝.csv',probes)
    summary=dict(jobs=len(rows),resolved=sum(r['verified'] for r in rows),frames=len(rows)*3,
                 probes=len(probes),rejected=sum(p['verified'] for p in probes),
                 failed=[r for r in rows+probes if not r['verified']],
                 permits=sum(r['permits'] for r in rows)+sum(p['permit'] for p in probes),
                 effects=sum(r['effects'] for r in rows)+sum(len(p['effects']) for p in probes),
                 device=False,authorized=False,offline=True)
    link_check.save(dest/'汇总.json',summary)
    (dest/'复盘.md').write_text(f"""# 失联后只读状态恢复

在 96 条同源离线中止任务上，校正视图有 {summary['resolved']}/96 条在三个时点均核对到真实序号与待核动作编号。三类拒绝试验中，{summary['rejected']}/288 条按预期不显示待核动作。全部检查累计给出 {summary['permits']} 个运动许可和 {summary['effects']} 个执行效果。仅查看状态，不会自动续跑。

[逐项复核](复核.csv) 保留原接口的重复帧序号和下一帧动作编号。重启时，原接口在去重帧返回 0，后续缺少历史待核编号。校正视图在重复帧及第一条新观测上只读取重启前保存的 SQLite 检查点和当时已有的事件答复，末帧读取最终会话。独立用签收数和任务编号核对三次，另查冻结的动作、接受记录和失联锁定状态。历史待核编号用于人工复核，不能当作已获批动作。

[拒绝试验](拒绝.csv) 包括三类输入。以仿真时间将账本推迟至 251 ms，超过原调度器的 250 ms 窗口。用非数据库文件模拟账本不可读，用错误的任务身份检查串单。拒绝时保留 REVIEW，不显示进度或待核编号。没有在真机、云端、实际网络或断电数据库上验证。

输入来自同批 link 封存。[设计](设计.json) 记录上游文件摘要和校正代码版本。[汇总](汇总.json) 分列结果与失败。原始任务评分未改，复核未增加地图或独立试次数。
""")
    print(summary)


def verify(dest,src=SOURCE):
    with tempfile.TemporaryDirectory() as tmp:
        check=Path(tmp)/'verify'
        batch(Path(src),check)
        dest=Path(dest)
        q.need(not dest.is_symlink() and {p.name for p in dest.iterdir()}=={p.name for p in check.iterdir()},
               'inventory')
        for path in check.iterdir():
            copy=dest/path.name
            q.need(not copy.is_symlink() and q.sha(path)==q.sha(copy),'changed '+path.name)


if __name__=='__main__':
    command=sys.argv[1]
    if command=='show':
        site,case=sys.argv[3:]
        row,_=run_one(Path(sys.argv[2]),site+'-'+case)
        print(json.dumps(row,ensure_ascii=False,indent=2))
    else:
        dict(run=batch,verify=verify)[command](*map(Path,sys.argv[2:]))
