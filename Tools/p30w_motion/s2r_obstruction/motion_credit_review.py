"""Audit the factorial runs using subset weights instead of ordered paths."""
from math import comb
from .motion_review import (read,write,save,HERE,Path,json,sys,check,TRAIN,TEST,sha,
                            avg,absolute,roster,unique)
from .motion_delay_review import same
from .motion_credit_run import GROUPS,pins,freeze

def audit(dest):
    check(json.loads((HERE/'credit.json').read_text())==pins() and
          json.loads((dest/'分摊冻结.json').read_text())==freeze(dest),'H6 frozen')
    for name in ('组合','分摊'):
        check(read(dest/(name+'C组.csv'))==[r for r in read(dest/(name+'.csv')) if r['key'] in TRAIN],
              'H6 C rows')
    rows=unique(read(dest/'组合.csv'),('key','lead','bits'),roster(tuple(map(str,range(32)))))
    credits=unique(read(dest/'分摊.csv'),('key','lead','group'),roster(GROUPS))
    used={(r['key'],r['lead'],r['arm']):r for r in read(dest/'回放.csv') if r['arm'] in ('base','advance')}
    for i in roster():
        ref=used[(*i,'base')]
        alt=used[(*i,'advance')]
        data=[rows[(*i,str(k))] for k in range(32)]
        axes=[credits[(*i,k)] for k in GROUPS]
        check(all(r[k]==ref[k] for r in data+axes for k in ('target','seed','feedback')) and
            all(r['measured']==ref['measured'] and r['proxy']==ref['real_force'] for r in data),
            'factorial inputs')
        check(all(r['trace']==base['trace'] and r['err']==base['err'] and r['force']==base['sim_force']
              for r,base in [(data[0],ref),(data[31],alt)]),'anchors')
        sim=[float(r['sim']) for r in data]
        for k,r in enumerate(data):
            same(sim[k]-float(r['measured']),float(r['err']))
        for k,r in enumerate(axes):
            bit=1<<k
            contributions={i:sim[i|bit]-sim[i] for i in range(32) if not (i&bit)}
            avg_value=sum(v/(5*comb(4,i.bit_count())) for i,v in contributions.items())
            same(avg_value,float(r['average']))
            same(min(contributions.values()),float(r['low']))
            same(max(contributions.values()),float(r['high']))
            same(contributions[0],float(r['single']))
            same(sim[31]-sim[0],float(r['total']))
        same(sum(float(r['average']) for r in axes),sim[31]-sim[0])
    return rows,credits

def run(dest,create=False):
    rows,credits=audit(dest)
    wheels=[r for r in read(dest/'反馈.csv') if r['group']=='wheel']
    def boundary(r):
        return max(abs(float(r[k])) for k in ('q','q1'))>=12.49
    detail=[]
    stages=[]
    mean_credit=[]
    for group,keys in [('All',TRAIN+TEST),('C',TRAIN),('D',TEST)]:
        for bits in (0,15,16,31):
            subset=[r for (key,lead,n),r in rows.items() if key in keys and int(n)==bits]
            stages.append(dict(group=group,bits=bits,n=len(subset),mae=absolute(subset,'err'),
                peak=max(abs(float(r['err'])) for r in subset),
                mean_force=avg(subset,'force'),
                force_mae=sum(abs(float(r['force'])-float(r['proxy'])) for r in subset)/len(subset)))
        for name in GROUPS:
            subset=[r for (key,lead,g),r in credits.items() if key in keys and g==name]
            mean_credit.append(dict(group=group,feature=name,n=len(subset),average=avg(subset,'average'),
                mean_abs=absolute(subset,'average'),peak=max(abs(float(r['average'])) for r in subset)))
        for gate in ('all','edge','interior'):
            x=[r for r in wheels if r['key'] in keys and (gate=='all' or (gate=='edge')==boundary(r))]
            detail.append(dict(group=group,gate=gate,n=len(x),
                same_position_nonzero_v=sum(r['q']==r['q1'] and float(r['v'])!=0. for r in x),
                held=absolute(x,'held_err') if x else '',
                next=absolute(x,'next_err') if x else '',
                improved=sum(abs(float(r['next_err']))<abs(float(r['held_err'])) for r in x)))
    meta=dict(segments=13,starts=52,full=len(rows),contributions=len(credits),endpoints=104,orders=120,
              threshold_rad=12.49,edge=sum(boundary(r) for r in wheels),total=len(wheels),
              frozen=sha(dest/'分摊冻结.json'),source=pins(),
              design_after_view=True,independent=False,adopted=False,trained=False,
              rollouts_including_repeats=dict(main=780,alignment=208,contributions=1664,total=2652))
    for name,records in [('轮位边界',detail),('分摊汇总',mean_credit),('组合汇总',stages)]:
        file=dest/(name+'.csv')
        if create:save(file,records)
        check(read(file)==[{k:str(v) for k,v in r.items()} for r in records],name)
    if create:write(dest/'分摊核对.json',meta)
    check(json.loads((dest/'分摊核对.json').read_text())==meta,'credit summary')
    print(json.dumps(meta,indent=2,ensure_ascii=False))

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2:]==['--write'])
