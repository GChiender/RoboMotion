"""Identity matched full resolution, alternate size and archived service times."""
from .clock_tools import *
import numpy as np
from collections import defaultdict
M=1000000

def stat(x):return list(map(float,np.percentile(x,[0,5,50,95,100])))
def risk(w):return bool(w['near'] or w['uncertain'])
def run():
    s,out,old=paths();ro=out.parent/'交付复核01';co=out.parent/'时效分解01'
    stages=read(out/'逐对预算.csv');oldraw=lines(signed(old,'gpu.jsonl'))
    tags=[];history=[];sv={}
    def historic(p):
        sv[str(p.relative_to(out.parent))]=digest(p)
        return lines(p)
    for variant in ['original1','fused1','fused2','original2','small_start','native_tail','small_tail','long']:
        if variant=='long':data=oldraw[4473:5049]
        elif variant.startswith(('original','fused')):data=historic(co/(variant+'.jsonl'))
        else:data=lines(signed(old,variant+'.jsonl'))
        for u in data:
            i=u['seq'] if 'seq' in u else u['batch']+4473
            offset=u['origin']-u['base'] if 'base' in u else 0
            ref=oldraw[i]
            need([a+offset for a in u['due']]==ref['due'],'delivery')
            for a,b in zip(u['views'],ref['views'],strict=True):
                need(a['camera']==b['camera'] and a['sha256']==b['sha256'],'old identity')
            vs=[v['full'] for v in u['views']];bs=[v['full'] for v in ref['views']]
            val=lambda w:any(z['alarm'] for z in w)
            history.append(dict(seq=i,variant=variant,age=(u['done']+offset-int(stages[i]['lower_estimate_ns']))/M,
               inference=(u['done']-u['infer'])/M,decode=(max(u['end'])-max(u['due']))/M,
               wait=(u['infer']-max(u['end']))/M,alarm=int(val(vs)),base=int(val(bs)),
               changed_people=sum(risk(a)!=risk(b) for a,b in zip(vs,bs))))
    write(out/'同帧异轮.csv',history)
    refs={r['sha256']:r for r in historic(ro/'old_clocks.jsonl')}
    alt={r['sha256']:r for r in lines(signed(old,'old_small.jsonl'))}
    for b in historic(ro/'old.jsonl'):
        z=[refs[u['sha256']] for u in b['views']]
        small=[alt[u['sha256']] for u in b['views']]
        need(all((u['camera'],u['sequence'])==(v['camera'],v['seq']) for u,v in zip(z,small)),'old id')
        need([u['host_ns'] for u in z]==b['rx'],'old rx')
        if len(z)<2:continue
        err=sum(v['clock_uncertainty_ns'] for v in z)
        skew=abs(z[1]['board_ns']-z[0]['board_ns'])
        tags.append(dict(batch=b['batch'],seq0=z[0]['sequence'],seq2=z[1]['sequence'],window=z[0]['window'],
            skew=skew,margin=10*M-err-skew,rx_skew=z[0]['host_ns']-z[1]['host_ns'],
            capture0=z[0]['dequeue_ns'],capture2=z[1]['dequeue_ns'],infer_orig=b['full_ns'],
            infer_small=small[0]['done']-small[0]['infer'],lost=sum(int(x['lost_people_risk']) for x in small),
            added=sum(int(x['added_people_risk']) for x in small)))
    write(out/'旧场配对.csv',tags)
    print('older',len(tags),'bad',sum(x['margin']<0 for x in tags),'rx flips',sum(x['rx_skew']<0 for x in tags))
    for v in dict.fromkeys(x['variant'] for x in history):
        z=[x for x in history if x['variant']==v]
        print(v,len(z),stat([x['age'] for x in z]),sum(x['alarm']!=x['base'] for x in z),sum(x['changed_people'] for x in z))
    print('C',stat([z['skew']/M for z in tags]),stat([z['capture0']/M for z in tags]))
    dump(out/'旧轮来源.json',sv)
if __name__=='__main__':run()
