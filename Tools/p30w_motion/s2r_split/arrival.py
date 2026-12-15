"""Forward only sensitivity to alternative link clock projections."""
from pathlib import Path
import sys
from s2r_isolation.score import timeline,observations
from .guard import HERE,read,save,require,sha

def latest(old,dq,tx,floor):
    require(len(dq)==len(tx)==len(floor)==2 and all(type(x)==int and x>=0 for x in
            [old,*dq,*tx,*[v for v in floor if v is not None]]),'nonnegative pair')
    return max(old,*(a+max(b,c or 0) for a,b,c in zip(dq,tx,floor,strict=True))),sum(x is not None for x in floor)

def run(directory,dest):
    link=HERE.parent/'link/正式'
    f=observations(2,None)
    require(sha(link/'D双摄.csv')=='50a2054771ad3f38a2503ac442f96ced9cff9e5aa1af4003aeb28e8ca928783e' and
            sha(link/'拆分15Hz.csv')=='7175343d01d75cd8dc6c3ea7a8ae98789c977357f24e1fe33af826529a8d8ca9','source changed')
    fixed=read(link/'D双摄.csv')
    views=read(link/'拆分15Hz.csv')
    detail=[];times=[]
    for n,(item,frame) in enumerate(zip(views,f,strict=True)):
        q=[int(item[k]) for k in ('qf','qr')]
        s=int(item['d_seq'])
        v=fixed[s]
        require(s==int(v['seq'])==frame[7] and frame[0]==int(item['seq']) and frame[5]==int(item['old'])
                and frame[3]==max(q),'bind split')
        tx=[int(v[k+'_tx']) for k in ('front','rear')]
        floor=[int(v[k+'_lb']) if v[k+'_lb'] else None for k in ('front','rear')]
        arrival,count=latest(frame[5],q,tx,floor)
        require(max(a+b for a,b in zip(q,tx))==int(item['join']),'split')
        detail.append(dict(seq=frame[0],source=s,sides=count,old=frame[5],split=int(item['join']),adjusted=arrival,delta=arrival-frame[5]))
        times.append((*frame[:5],arrival,*frame[6:]))
    prior=read(directory/'交接.csv')
    summaries=[]
    for name in ['old','new']:
        tick=[x for x in prior if x['source']==name]
        out=timeline(times,[int(x['latency_ns']) for x in tick])
        for r,s,x in zip(detail,tick,out,strict=True):
            require(r['seq']==x['seq']==int(s['seq']) and x['slack_ns']<=int(s['slack_ns']),'ordering')
            r.update({name+'_slack':x['slack_ns'],name+'_late':x['late'],name+'_before':int(s['late'])})
        summaries.append(dict(name=name,total=len(out),distinct=len(set(r['source'] for r in detail)),
            marked=sum(x['sides']==2 for x in detail),changed=sum(r['delta']>0 for r in detail),
            max_delta_ns=max(x['delta'] for x in detail),original=sum(int(x['late']) for x in tick),
            sensitivity=sum(x['late'] for x in out),worst=min(x['slack_ns'] for x in out)))
    dest.mkdir()
    save(dest/'敏感性.csv',summaries);save(dest/'逐对.csv',detail)
    print(summaries)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
