"""Local inspector and single-job runner. No arbitrary model, map, or command targets."""
import sys,tempfile
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from s2r_frontier import patrol as prev
from s2r_mission.branch import g,m,read,require
from . import batch as b,evaluate as ev,pulse,fresh
ORIGIN=prev.ORIGIN
ROOT=Path('视觉/停车航向01')
POLICIES={'接近校时':'baseline','提前修正':'predict','停车补偿':'hold','限时补偿':'pulse'}
SUB={'predict':'提前核验','hold':'停车核验','pulse':'限时核验'}
NEW=tuple('K'+str(i) for i in range(201,213))

def request(site,provider='混合架构',policy='接近校时',model='sr9',surface='DW'):
    if policy not in POLICIES or provider not in prev.old.source.PROVIDERS:raise ValueError('未知仿真路径')
    if site in NEW:
        if surface not in fresh.SURFACES or model!='sr9' or POLICIES[policy] not in fresh.VERSIONS:
            raise ValueError('K 组只接受 SR9、双地面和首次冻结的三种方法')
    else:
        if surface!='DW':raise ValueError('历史组只接受 DW')
        prev.request(site,provider,'接近校时',model)
    return site,prev.old.source.PROVIDERS[provider],POLICIES[policy],model,surface

def dispatch(s,mode,variant,dyn,surface,record=ORIGIN/ROOT):
    trained=record/'训练'
    if s in NEW:
        model,new,cfg,_,_=fresh.setup(ORIGIN,trained)
        maps=cfg['sites'];meta=cfg['meta']
        require(m.load(record/'双地面/设计.json')==cfg,'geometry')
        table=record/'双核验/任务.csv'
    elif variant=='baseline':
        return prev.combined(s,mode,'screen',dyn)
    else:
        with ExitStack() as stack:
            if variant=='pulse':stack.enter_context(pulse.options())
            maps,model,meta=b.run.setup(ORIGIN)
            new=b.train.load(trained)
        table=record/SUB[variant]/'任务.csv'
    ref,=[a for a in read(table) if (a['site'],a['variant'],a['model'],a.get('surface','DW'))==(s,variant,dyn,surface)]
    out=Path(tempfile.mkdtemp(prefix='p30w-arrival-'+s+'-'))
    print('本机离线巡检',s,maps[s]['label'],mode,variant,dyn,surface,out,flush=True)
    root=out/surface/variant if s in NEW else out/b.channel(dyn)
    b.run.prepare(root,maps)
    if surface=='W':(root/'sync100/late/45/normal/normal/bounded/W/ramp').mkdir(parents=True)
    original=g.d.simulate
    def choose(job):
        require(list(job[4:])==['hybrid','normal'],'provider')
        return original((*job[:4],mode,'normal'))
    with patch.object(g.d,'simulate',choose),ExitStack() as stack:
        if s in NEW:rec=fresh.task((ORIGIN,out,model,new,meta['margin'],s,variant,surface))
        else:
            if variant=='pulse':stack.enter_context(pulse.options())
            rec=b.task((ORIGIN,out,model,meta['margin'],new,s,dyn,variant))
    f,row,steps,photos,choices,checks=ev.verify_one(ORIGIN,maps,model,new,meta,root,s,dyn,variant,rec)
    header=m.load(f.parent.parent/'result.json')
    require(header['mode']==mode and header['surface']==surface,'different configuration')
    status=prev.old.check(row,ref)
    m.write(out/'验收.json',dict(site=s,offline=True,provider=mode,method=variant,model=dyn,surface=surface,
       outcome=status,reference=ref['trace'],row=row,receipts=steps,photos=photos,choices=choices,arrival=checks))
    print(status,row['reason'],'阶段',row['steps'],'/',row['tasks'],'签收',row['signed'],'/ 3','轨迹一致',row['trace']==ref['trace'])
    return 0 if status=='完成' else 3

def main(args):
    if args==['--list']:
        print('P、F 组　接近校时 | 提前修正 | 停车补偿 | 限时补偿　DW　混合架构 | GPTAgent')
        print('K 组　接近校时 | 提前修正 | 停车补偿　sr9　W | DW')
        for s,r in m.load(ORIGIN/ROOT/'双地面/设计.json')['sites'].items():print(s,r['label'],r['challenge'])
        print('以下为原入口支持的历史选项')
        return prev.main(args)
    if not 1<=len(args)<=5:raise SystemExit('patrol.sh --list 或 patrol.sh P04 [混合架构|GPTAgent] [策略] [sr9|fit1] [DW|W]')
    if len(args)>=3 and args[2] not in POLICIES and args[0] not in NEW:return prev.main(args)
    return dispatch(*request(*args))

if __name__=='__main__':raise SystemExit(main(sys.argv[1:]))
