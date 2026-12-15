"""Single-site test runner; the only execution target is local MuJoCo."""
import sys,tempfile
from pathlib import Path
from unittest.mock import patch
from s2r_horizon import patrol as source
from s2r_mission.operator import verdict
from . import common,late,experiment,verify
from .late import t,m,require

POLICIES={'原策略':'base','轮速积分':'both','按需补偿':'late','直线防滑':'common'}
BATCH={'base':'基线','both':'全图','late':'按需','common':'共模'}
ROOT=Path('视觉/停靠裕量01')


def request(site,provider='混合架构',policy='原策略'):
    if site not in source.SITES or provider not in source.PROVIDERS or policy not in POLICIES:
        raise ValueError('仅接受 --list 中的地图、混合架构 或 GPTAgent、四个预定义的仿真策略')
    return site,source.PROVIDERS[provider],POLICIES[policy]


def check(result,record):
    if any(str(result[k])!=record[k] for k in ('trace','reason','strict','steps','tasks','signed','end_ms')):
        return '待复核'
    return verdict(result)


def dispatch(site,mode,method):
    origin=source.O
    maps,_,_,_,info=t.inputs(origin)
    root=Path(tempfile.mkdtemp(prefix='sim-'+site+'-'))
    print('本机仿真',site,maps[site]['label'],mode,method,root,flush=True)
    original=t.g.d.simulate
    def select(job):
        require(list(job[4:])==['hybrid','normal'],'unexpected provider')
        return original((*job[:4],mode,'normal'))
    group=BATCH[method]
    arm='late' if method=='common' else method
    folder=experiment.paths(root/group,'normal',arm)
    (folder/'DW/ramp').mkdir(parents=True)
    m.write(folder/'地图.json',maps)
    fn={'base':experiment.run_task,'both':experiment.run_task,'common':common.one,'late':late.run}[method]
    with patch.object(t.g.d,'simulate',select):
        item=fn((origin,root/group,site,'sr9',arm,'normal'))
    results=verify.verify((origin,root,group,maps,info['noise'],item))
    row,acks,resets,photos,stops=results
    run=m.load((root/row['path']).parent.parent/'result.json')
    require(run['mode']==mode and run['attempts']==(['OK'] if mode=='gpt' else ['TIMEOUT','OK']),'provider')
    # The external result table is first read after simulation and independent validation.
    rows=experiment.read(origin/ROOT/'对照/全组.csv')
    ref,=[x for x in rows if (x['site'],x['model'],x['method'])==(site,'sr9',method)]
    status=check(row,ref)
    payload=dict(site=site,provider=mode,method=method,offline=True,reference=ref['trace'],outcome=status,
                 row=row,acks=acks,restarts=resets,photos=photos,stops=stops)
    m.write(root/'验收.json',payload)
    print(status,row['reason'],'阶段',row['steps'],'/',row['tasks'],'签收',row['signed'],'/ 3',
          '轨迹一致',row['trace']==ref['trace'])
    return 0 if status=='完成' else 3


def main(argv):
    if argv==['--list']:
        print('混合架构 | GPTAgent　　'+' | '.join(POLICIES))
        return source.main(argv)
    if not 1<=len(argv)<=3:raise SystemExit('patrol.sh --list 或 patrol.sh P19 [混合架构|GPTAgent] [原策略|轮速积分|按需补偿|直线防滑]')
    try:job=request(*argv)
    except ValueError as exc:raise SystemExit(str(exc)) from None
    return dispatch(*job)
if __name__=='__main__':sys.exit(main(sys.argv[1:]))
