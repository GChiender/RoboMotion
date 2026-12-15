"""Scripted proposals and local physics only. Unknown jobs never reach an executor."""
from pathlib import Path
import tempfile,sys
from unittest.mock import patch
from s2r_margin import patrol as old
from s2r_mission.branch import m,read,require,g
from . import batch,audit

POLICIES={'原策略':'base','直线防滑':'straight','直接延迟':'raw100','参考校时':'sync100'}
FRESH=tuple(f'F{i:02d}' for i in range(1,33))
ORIGIN=old.source.O
ARCHIVE=ORIGIN/'视觉/巡检新图01'

def request(site,provider='混合架构',policy='原策略',model='sr9'):
    if policy=='接近校时' and provider in old.source.PROVIDERS:
        if (site in FRESH and model in ('sr9','fit1')) or (site in old.source.SITES and model=='sr9'):
            return site,old.source.PROVIDERS[provider],'screen',model
    if (site not in FRESH or provider not in old.source.PROVIDERS or policy not in POLICIES or
        model not in ('sr9','fit1') or (model=='fit1' and policy not in ('原策略','直线防滑'))):
        raise ValueError('仅接受 --list 中锁定的离线实验')
    return site,old.source.PROVIDERS[provider],POLICIES[policy],model

def dispatch(s,mode,kind,dyn,archive=ARCHIVE):
    maps,plan=batch.dataset(ORIGIN,'新图')
    require(m.load(archive/'新图/地图.json')==maps and m.load(archive/'新图/冻结.json')==plan,'map or source mismatch')
    require([s,dyn,kind] in plan['jobs'],'unregistered')
    base=Path(tempfile.mkdtemp(prefix='p30w-frontier-'+s+'-'))
    dest=base/'新图'
    folder=batch.experiment.paths(dest/kind,'normal',batch.arm(kind))
    (folder/'DW/ramp').mkdir(parents=True)
    m.write(folder/'地图.json',maps)
    print('本机离线巡检',s,maps[s]['label'],mode,kind,dyn,base,flush=True)
    original=g.d.simulate
    def choose(args):
        require(list(args[4:])==['hybrid','normal'],'proposals')
        return original((*args[:4],mode,'normal'))
    with patch.object(g.d,'simulate',choose):
        result=batch.execute((ORIGIN,dest,s,dyn,kind))
    rows,steps,resets,photos,holds,moments=audit.audit((ORIGIN,dest,maps,plan['noise'],(s,dyn,kind),result),mode)
    row,=rows
    ref,=[r for r in read(archive/'新图核验/任务.csv') if (r['site'],r['method'],r['model'])==(s,kind,dyn)]
    status=old.check(row,ref)
    payload=dict(offline=True,site=s,provider=mode,method=kind,model=dyn,outcome=status,reference=ref['trace'],
                 row=row,receipts=steps,release=resets,photos=photos,holds=holds,anchors=moments)
    m.write(base/'验收.json',payload)
    print(status,row['reason'],'阶段',row['steps'],'/',row['tasks'],'签收',row['signed'],'/ 3','轨迹一致',row['trace']==ref['trace'])
    return 0 if status=='完成' else 3

def combined(s,mode,kind,dyn,source=ORIGIN/'视觉/接近串联01'):
    from . import transfer as tx,transfer_score as ts
    maps,model,plan=tx.setup(ORIGIN)
    require(request(s,policy='接近校时',model=dyn)[2:]==('screen',dyn) and kind=='screen','scope')
    base=Path(tempfile.mkdtemp(prefix='p30w-combined-'+s+'-'))
    print('本机离线巡检',s,maps[s]['label'],mode,kind,dyn,base,flush=True)
    root=base/'screen'
    tx.prepare(root,maps)
    simulate=g.d.simulate
    def choose(args):
        require(list(args[4:])==['hybrid','normal'],'proposals')
        return simulate((*args[:4],mode,'normal'))
    with patch.object(g.d,'simulate',choose):
        item=tx.execute((ORIGIN,root,model,plan['margin'],s,dyn))
    rows,steps,resets,photos,holds,moments=audit.audit((ORIGIN,root,maps,plan['noise'],(s,dyn,tx.ARM),item['item']),mode)
    row,=rows
    if s in FRESH:
        b,=[r for r in read(ARCHIVE/'新图核验/任务.csv') if r['site']==s and r['method']=='base' and r['model']==dyn]
        ref=ARCHIVE/b['path']
    else:
        b,=[r for r in read(ORIGIN/'视觉/停靠裕量01/对照/全组.csv') if r['site']==s and r['method']=='base' and r['model']==dyn]
        ref=ORIGIN/b['source']
    require(m.sha(ref)==b['trace'],'archived original')
    proof,choices=ts.check_result(base/row['path'],ref,maps,model,plan['margin'],root/(s+'.npz'),row,b,kind)
    if s in FRESH and dyn=='sr9':
        rec,=[r for r in read(source/'联合/接近对照.csv') if r['site']==s and r['version']==kind]
    else:
        rec,=[r for r in read(source/'迁移核验/迁移.csv') if r['site']==s and r['model']==dyn]
    status=old.check(row,rec)
    m.write(base/'验收.json',dict(offline=True,site=s,provider=mode,method=kind,model=dyn,outcome=status,
        reference=rec['trace'],row=row,policy=proof,choices=choices,receipts=steps,release=resets,photos=photos,holds=holds,anchors=moments))
    print(status,row['reason'],'阶段',row['steps'],'/',row['tasks'],'签收',row['signed'],'/ 3','轨迹一致',row['trace']==rec['trace'])
    return 0 if status=='完成' else 3

def main(argv):
    if argv==['--list']:
        print('接近校时　F 系列 sr9、fit1 及 P 系列 sr9，均为本机离线复验')
        print('F01–F32　混合架构 | GPTAgent　原策略 | 直线防滑 | 直接延迟 | 参考校时　sr9 | fit1（仅前两策略）')
        for s,v in m.load(ARCHIVE/'新图/地图.json').items():print(s,v['label'],v['challenge'])
        print('P 系列历史图，沿用原入口和策略名')
        return old.main(argv)
    if not 1<=len(argv)<=4:raise SystemExit('patrol.sh --list 或 patrol.sh F04 [混合架构|GPTAgent] [策略] [sr9|fit1]')
    if len(argv)>=3 and argv[2]=='接近校时':return combined(*request(*argv))
    if argv[0] in old.source.SITES:return old.main(argv)
    return dispatch(*request(*argv))

if __name__=='__main__':sys.exit(main(sys.argv[1:]))
