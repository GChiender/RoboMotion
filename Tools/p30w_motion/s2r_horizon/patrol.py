"""Local, scripted, one-site mission launcher for the fixed 124-layout experiment."""
from pathlib import Path
import tempfile,sys
from unittest.mock import patch
import numpy as np
from s2r_mission import audit,operator
from s2r_mission.branch import m,require,read,g
from s2r_precision import verify
from . import trials as t,gate

O=operator.ORIGIN
SITES=(*operator.sites(),*t.geometry.FRESH)
POLICIES={'原策略':'base','上轮候选':'prior','保守修正':'screen'}
PROVIDERS={'混合架构':'hybrid','GPTAgent':'gpt'}


def request(site,provider='混合架构',policy='原策略'):
    if site not in SITES or provider not in PROVIDERS or policy not in POLICIES:
        raise ValueError('请按 --list 选择布局和已定义的离线调度、策略')
    return site,PROVIDERS[provider],POLICIES[policy]


def dispatch(s,mode,arm):
    maps,model,_,_,info=t.inputs(O)
    src=O/t.TARGET
    require(info==m.load(src/'任务/冻结.json') and maps==m.load(src/'任务/地图.json'),'changed inputs')
    ref,=[a for a in read(src/'核验/任务.csv') if (a['model'],a['site'],a['method'])==('sr9',s,arm)]
    out=Path(tempfile.mkdtemp(prefix='p30w-offline-'+s+'-'))
    print('本机仿真',s,maps[s]['label'],mode,arm,'输出',out,flush=True)
    root=out/arm/t.method(arm)
    directory=root/'45/normal/normal/bounded'
    (directory/'DW/ramp').mkdir(parents=True)
    m.write(directory/'地图.json',maps)
    previous=g.d.simulate
    def use_local(params):
        require(list(params[4:])==['hybrid','normal'],'scripted input')
        return previous((*params[:4],mode,'normal'))
    with patch.object(g.d,'simulate',use_local):
        item=t.one((O,out,model,info['margin'],s,'sr9',arm))
    p,f=audit.locate(root,item['entry'])
    h=m.load(p/'result.json')
    require(h['mode']==mode and h['attempts']==(['TIMEOUT','OK'] if mode=='hybrid' else ['OK']),'provider')
    with verify.calibration('lens'):
        q,acks,resumes,photos=m.score.single((root,maps,O/t.CAM,45,item['entry'],info['noise']))
    review=m.load(f/'review.json')
    review['initial_xy']=maps[s]['start']
    factory=gate.factory(info['margin']) if arm=='screen' else t.c.Terminal
    with np.load(f/'trace.npz') as z,np.load(p/'actions.npz') as a,patch.object(t.c,'Terminal',factory):
        audit.replay(z['observations'],z['requested'],review,a['log'],a['decision'],model if arm!='base' else None)
    require(len(acks)==q['steps'] and sum(int(a['signed']) for a in photos)==q['signed'],'receipts')
    require(m.sha(p/'actions.npz')==item['actions'] and m.sha(f/'trace.npz')==q['trace'],'tape')
    matched=all(str(q[k])==ref[k] for k in ['trace','reason','tasks','strict','steps','signed'])
    status=operator.verdict(q) if matched else '待复核'
    m.write(out/'验收.json',dict(site=s,mode=mode,arm=arm,offline=True,status=status,matching=matched,
        summary=q,acks=acks,releases=resumes,photos=photos))
    print(status,q['reason'],'步骤',q['steps'],'/',q['tasks'],'点检',q['signed'],'/ 3','与封存一致',matched)
    return 0 if status=='完成' else 3


def main(args):
    if args==['--list']:
        maps=m.load(O/t.TARGET/'任务/地图.json')
        for s in SITES:print(s,maps[s]['label'],maps[s]['challenge'])
        return 0
    if not 1<=len(args)<=3:
        raise SystemExit('patrol.sh --list 或 patrol.sh P121 [混合架构|GPTAgent] [原策略|上轮候选|保守修正]')
    try:job=request(*args)
    except ValueError as err:raise SystemExit(str(err)) from None
    return dispatch(*job)


if __name__=='__main__':sys.exit(main(sys.argv[1:]))
