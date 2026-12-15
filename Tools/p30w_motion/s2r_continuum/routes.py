"""Compare original and candidate runs at the same simulation tick. Do not warp a differing route."""
from pathlib import Path
import sys,numpy as np
from .core import HERE,PARENT,read,save,require,sha

def divergence(x,y):
    n=min(len(x),len(y))
    if not n or x.shape[1:]!=y.shape[1:]:raise ValueError('unpaired channels')
    changes=np.flatnonzero((x[:n]!=y[:n]).reshape(n,-1).any(axis=1))
    return (int(changes[0])*20 if len(changes) else None,len(changes),20*(len(y)-len(x)))

def build(dest):
    def source(folder,name):
        base=folder/('评估'+name)
        frames=read(base/'执行.csv')
        photos=read(base/'到站.csv')
        require(len(frames)==32 and len(photos)==96,'maps')
        for r in frames:
            p=folder/('实跑'+name)/'试验/pauseC/4/ok'/r['site']/r['source']
            require(sha(p)==r['trace'] and r['complete']=='1','trace')
            yield r,p,[w for w in photos if w['site']==r['site']]
    result=[]
    for (x,p,m),(y,q,n) in zip(source(PARENT,'ahead'),source(HERE,'fresh'),strict=True):
        require(all(x[k]==y[k] for k in ['site','shape_sha256','route_sha','mode']) and len(m)==len(n)==3,'pair')
        record=dict(site=x['site'],old_ms=x['end_ms'],new_ms=y['end_ms'],delta_ms=int(y['end_ms'])-int(x['end_ms']),
             alarm_ms=int(y['first_alarm_ms'])-int(x['first_alarm_ms']),resume_ms=int(y['resume_ms'])-int(x['resume_ms']),
             same_photos=sum(i['photo']==j['photo'] for i,j in zip(m,n)))
        for k,(i,j) in enumerate(zip(m,n),1):
            record['ack'+str(k)+'_ms']=int(j['ack'])-int(i['ack'])
        with np.load(p) as u,np.load(q) as v:
            require(np.array_equal(u['warm'],v['warm']),'initial state')
            for k in ['observations','requested','command','mit','plant']:
                first,count,delta=divergence(u[k],v[k])
                require(delta==record['delta_ms'],'ticks')
                record[k+'_tick_ms']=first
                record[k+'_changed']=count
        result.append(record)
    save(dest,result)
    print('different tick histories', {k:sum(r[k+'_changed']>0 for r in result) for k in ['observations','command','mit','plant']})
if __name__=='__main__':build(Path(sys.argv[1]))
