"""Check every received frame independently against the reconstructed RGB, motion and map."""
from .patrol import *
from s2r_mapshift import score as review
from s2r_mapshift.epoch import EpochGate
from s2r_mapshift.epoch_current import decide_current
from collections import Counter
from functools import partial
import numpy as np

def timeline(i,arm,delay,r,a):
    lag=delay+40*(arm=='lag' or (arm=='retry' and i==0))
    if (r['ms']!=a['captured'] or r['version']!=a['revision'] or r['reading']!=a['word']
        or a['ready']-r['ms']!=lag or (lag>125)!=(a['reason']=='image_stale')):
        raise ValueError('clock or delivery')
    return lag
def check(dest,row):
    site,arm,mode,delay,entry,index=row
    base=dest/arm
    folder=base/(site+'_'+mode)
    d=json.loads((folder/'log.json').read_text())
    trail=json.loads((folder/'receipts.json').read_text())
    require(trail['index']==index and trail['arm']==arm and trail['delay']==delay,'window')
    with np.load(folder/'trace.npz') as z:sense=z['sensors']
    gate=EpochGate()
    frames=[]
    for j,b in enumerate(d['boards']):
        for k,r in enumerate(b['captures']):
            i=3*j+k
            a=trail['rows'][i]
            lag=timeline(i,arm,delay,r,a)
            point=sense[(a['ready']+3200)//20-1]
            require(int(point[0])==a['ready'] and int(point[5])==int(a['still']) and a['ready']<b['ms'],'unavailable')
            replay=gate.frame(a['ready'],r['ms'],r['version'],r['reading'],a['still'])
            require(all(a[n]==v for n,v in replay.items()),'arrival')
            frames.append(dict(site=site,arm=arm,round=j+1,seq=k+1,wait_ms=lag,**a))
        commit=decide_current(gate,b['ms'],b['stamp'],b['current'],b['blocked'],bool(sense[(b['ms']+3200)//20-1,5]))
        require(commit['decision']==b['decision'] and commit['reason']==b['reason'],'review')
    require(len(frames)==len(trail['rows']),'unclaimed')
    with patch.object(review,'goal',lambda m,c:'stale') if arm=='lag' else __import__('contextlib').nullcontext():
        stat,acts,boards,xy,axes,stop=review.one((base,site,mode,entry))
    require(not stop,'unexpected stop')
    stat.update(arm=arm,window=index,delay_ms=delay,shape=entry[0]['shape'],first=boards[0]['decision'] if boards else '',
        holds=sum(r['decision']=='hold' for r in boards),expired=sum(r['reason']=='image_stale' for r in frames),
        sign_sha=sha(folder/'sign.npz') if frames else '',delivery_sha=sha(folder/'receipts.json'))
    if arm in ('retry','lag') and boards:require(stat['first']=='hold','bad release')
    return [stat],*[ [dict(r,arm=arm) for r in group] for group in (acts,boards,xy,axes)],frames
def extension(dest,out,n):
    from . import buildings
    plan=json.loads((dest/'计划.json').read_text())
    require(plan['base']==stamp() and plan['program']==sha(Path(buildings.__file__)),'program')
    require(plan['jobs']==json.loads(json.dumps(buildings.design(n))),'layouts')
    evaluate(dest,out,n,plan['jobs'],('normal','lag'))
def run(dest,out,n):
    require(stamp()==json.loads((dest/'计划.json').read_text()),'code or validation set')
    evaluate(dest,out,n,panel(),MODES)
def evaluate(dest,out,n,tasks,modes):
    with ProcessPoolExecutor(n) as pool:results=list(pool.map(partial(check,dest),tasks))
    out.mkdir()
    for i,name in enumerate(['工单','回执','读牌','轨迹','逐轴','送达']):
        dump(out/(name+'.csv'),[item for result in results for item in result[i]])
    records=[r[0][0] for r in results]
    groups=[]
    for arm in modes:
        rows=[r for r in records if r['arm']==arm]
        totals=Counter(r['outcome'] for r in rows)
        groups.append(dict(arm=arm,total=len(rows),**{k:totals[k] for k in ('complete','returned','isolated','stale')},
          **{k:sum(r[k] for r in rows) for k in ('verified','visits','contact','invalid','settled','holds','expired','ticks','readings')},
          min_m=min(r['lower_m'] for r in rows),max_home_mm=max((r['home_mm'] for r in rows if r['outcome']=='complete'),default=None)))
    dump(out/'分组.csv',groups)
    put(out/'地图.json',{s:dict(record=e[0],shape=e[1],plans=e[2]) for s,arm,_,_,e,_ in tasks if arm=='normal'})
    print(*groups,sep='\n')
if __name__=='__main__':
    if len(sys.argv)>3:extension(HERE/'新场',Path(sys.argv[1]),int(sys.argv[2]))
    else:run(HERE/'巡检',Path(sys.argv[1]),int(sys.argv[2]))
