"""Pair the unchanged agent inputs, observe the first changed request and verify equal prehistories."""
import sys
from pathlib import Path
import numpy as np
from s2r_earlystop.compare import at,pair,trace,align,require,read,sha,csv_out
from .experiment import PARENT
from .context import write

def prefix(root,a,b):
    n=int(b['first_edit_ms'])//20 if b['first_edit_ms'] else None
    with np.load(trace(root,a)) as x,np.load(trace(root,b)) as y:
        for key in ('requested','command','plant','mit','observations'):
            require(np.array_equal(x[key][:n],y[key][:n]),'unexpected change before edit '+key)
        for k in ('warm','axis','columns'):require(np.array_equal(x[k],y[k]),'configuration')
        u,v=x['requested'],y['requested']
        size=min(len(u),len(v))
        dif=np.flatnonzero((u[:size]!=v[:size]).any(axis=1))
        return int(dif[0])*20 if len(dif) else None

def compare(root,out):
    def data(g,p=out):return read(p/(g+'.csv'))
    old=at(data('短段',PARENT/'核验')+data('净空',PARENT/'核验'))
    dev={g:at(data(g)) for g in ('原控','纠偏','微调','转向')}
    scores=[]
    for k,a in dev['原控'].items():
        prior=old[k]
        trace(PARENT,prior)
        require(all(a[f]==prior[f] for f in ('trace','route','reason','images_sha','messages_sha')),'parent comparison')
        line=dict(batch=k[0],site=k[1],kind=k[2],verified=a['trace'])
        for g,now in dev.items():
            r=now[k]
            require(a['route']==r['route'],'changed route')
            line[g+'_first_ms']=prefix(root,a,r)
            for f in ('reason','complete','first_mm','first_deg','first_ack','edits','first_edit_ms','trace'):
                line[g+'_'+f]=r[f]
        scores.append(line)
    changes=[]
    for r in data('旧图'):
        p=old[r['batch'][6:],r['site'],r['kind']]
        trace(PARENT,p);trace(root,r)
        require(p['route']==r['route'],'old route')
        changes.append(pair('旧图',p,r))
    fold=[];summary=[]
    new=at(data('新图'))
    for site in data('布局'):
        s,k=site['site'],site['kind']
        a=new['guard_once_late_forecast',s,k]
        b=new['guard_return_late_forecast',s,k]
        c=new['guard_empty_clear_forecast',s,'avoid_clear']
        fold.append(dict(**pair('新图',a,b),**align(root,a,b)))
        line=dict(site=s,label=site['label'],family=site['family'])
        for g,row in zip(('empty','single','return'),(c,a,b)):
            for f in ('trace','reason','passed','complete','panels','signed','end_ms','strict500','alert8','graph8','first_mm','home_mm','heading_deg','frames'):
                line[g+'_'+f]=row[f]
        summary.append(line)
    require(list(map(len,(scores,changes,fold,summary)))==[6,24,32,32],'comparisons')
    hashes={}
    for k,rr in [('开发',scores),('前后',changes),('折返',fold),('逐图',summary)]:
        p=out/(k+'.csv')
        csv_out(p,rr);hashes[p.name]=sha(p)
    write(out/'配对.json',dict(files=hashes,development=6,changes=24,returns=32,sites=32,device=False))
    print('MATCH 6 x 4, 24 prior comparisons, 32 triplets')

if __name__=='__main__':compare(Path(sys.argv[1]),Path(sys.argv[2]))
