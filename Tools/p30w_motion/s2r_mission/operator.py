"""One local scripted LangGraph job. No device or model-service adapter."""
import sys, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import audit, missions
from .branch import m, g, require, read
from s2r_precision import verify

ORIGIN=(Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z')
SOURCE=ORIGIN/'视觉/到位策略01'


def sites():
    return tuple('P%02d'%i for i in range(1,121) if not (49<=i<=64 or 77<=i<=80))


def request(site,provider='混合架构',policy='原策略'):
    modes={'混合架构':'hybrid','GPTAgent':'gpt'}
    policies={'原策略':'base','候选':'policy'}
    if site not in sites() or provider not in modes or policy not in policies:
        raise ValueError('未知布局、调度路径或策略')
    return site,modes[provider],policies[policy]


def verdict(q):
    ok=(q['strict']==1 and q['signed']==3 and q['tasks']==q['steps'] and q['reason']=='complete')
    return '完成' if ok else '待复核'


def launch(site,mode,arm):
    maps,model,meta=missions.inputs(ORIGIN,SOURCE/'训练')
    require(set(maps)==set(sites()),'registry changed')
    frozen=m.load(SOURCE/'闭环/冻结.json')
    require(missions.files()==frozen['code'] and frozen['maps']==m.sha(SOURCE/'闭环/地图.json')
            and maps[site]['hash']==m.load(SOURCE/'闭环/地图.json')[site]['hash'],'different design')
    ref,=[z for z in read(SOURCE/'对照/逐图.csv') if z['site']==site and z['model']=='sr9']
    out=Path(tempfile.mkdtemp(prefix='p30w-sim-'+site+'-'))
    print('离线仿真',site,maps[site]['label'],mode,arm,'输出',out,flush=True)
    root=out/arm
    directory=root/'45/normal/normal/bounded'
    (directory/'DW/ramp').mkdir(parents=True)
    m.write(directory/'地图.json',maps)
    original=g.d.simulate
    def choose(args):
        require(args[4:] == ('hybrid','normal') or list(args[4:])==['hybrid','normal'],'simulation only')
        return original((*args[:4],mode,'normal'))
    cam=ORIGIN/'视觉/本台图像时序01'
    with patch.object(g.d,'simulate',choose):
        item=missions.run((out,cam,model,site,'sr9',arm))
    rec=item['entry']
    p,f=audit.locate(root,rec)
    h=m.load(p/'result.json')
    require(h['mode']==mode and h['attempts']==(['TIMEOUT','OK'] if mode=='hybrid' else ['OK']),'provider')
    with verify.calibration('lens'):
        q,acks,releases,photos=m.score.single((root,maps,cam,45,rec,meta['noise_ticks']))
    review=m.load(f/'review.json')
    review['initial_xy']=maps[site]['start']
    with np.load(f/'trace.npz') as z,np.load(p/'actions.npz') as a:
        audit.replay(z['observations'],z['requested'],review,a['log'],a['decision'],model if arm=='policy' else None)
    require(m.sha(p/'actions.npz')==item['actions'] and m.sha(f/'trace.npz')==q['trace'],'logs')
    require(sum(int(x['signed']) for x in photos)==q['signed'] and len(acks)==q['steps'],'receipts')
    matched=q['trace']==ref[arm+'_trace']
    status=verdict(q) if matched else '待复核'
    m.write(out/'验收.json',dict(site=site,mode=mode,arm=arm,status=status,offline=True,
        same_trace=matched,summary=q,acks=acks,releases=releases,photos=photos))
    print(status,q['reason'],'签收',q['signed'],'/ 3','步骤',q['steps'],'/',q['tasks'],'轨迹与封存一致',matched)
    return 0 if status=='完成' else 3


def main(args):
    if args==['--list']:
        maps=m.load(SOURCE/'闭环/地图.json')
        for s in sites():print(s,maps[s]['label'],maps[s]['challenge'])
        return 0
    if not 1<=len(args)<=3:
        raise SystemExit('patrol.sh --list 或 patrol.sh P101 [混合架构|GPTAgent] [原策略|候选]')
    try:job=request(*args)
    except ValueError as err:raise SystemExit(str(err)) from None
    return launch(*job)


if __name__=='__main__':sys.exit(main(sys.argv[1:]))
