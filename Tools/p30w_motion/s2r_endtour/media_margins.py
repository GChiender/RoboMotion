"""Independent linear merge of the same timestamp records, with clock uncertainty added."""
from collections import defaultdict
import csv,json
if __package__:
    from .media import WORK,bound,read_object,check
else:
    from media import WORK,bound,read_object,check

def forward(source,reference):
    if not reference:return {}
    hits={}
    j=0
    for x in source:
        while j+1<len(reference) and abs(x-reference[j+1])<abs(x-reference[j]):
            j+=1
        hits[x]=reference[j]
    return hits

def review(a,b):
    x,y=sorted(a),sorted(b)
    ahead=forward(x,y)
    back=forward(y,x)
    pairs=[(u,v) for u,v in ahead.items() if back[v]==u and abs(u-v)<=50_000_000]
    margin=[abs(i-j)+a[i]+b[j] for i,j in pairs]
    result=dict(paired=len(pairs),max_guard_ns=max(margin,default=None))
    for lim in (10,25,50):
        result[f'within{lim}ms']=sum(abs(i-j)<=lim*1_000_000 for i,j in pairs)
        result[f'guard{lim}ms']=sum(t<=lim*1_000_000 for t in margin)
    return result

def verify():
    records=defaultdict(lambda:defaultdict(dict))
    boots={}
    for (sid,cam,_),members in bound():
        for line in read_object(members['jsonl']).splitlines():
            r=json.loads(line)
            boot=boots.setdefault(r['boot_id'],'G'+str(len(boots)+1))
            lookup=records[sid,boot][cam]
            t=r['board_unix_ns']
            check(t not in lookup,'same timestamp')
            lookup[t]=r['clock_uncertainty_ns']
    with (WORK/'正式/双摄配对.csv').open() as f:
        for row in csv.DictReader(f):
            key=row['sid'],row['board_epoch']
            streams=records.pop(key)
            result=review(streams['video0'],streams['video2'])
            check(all(result[k]==int(row[k]) for k in ('paired','within10ms','within25ms')),'pair disagreement')
            print(*key,json.dumps(result,sort_keys=True))
    check(not records,'unexpected run')

if __name__=='__main__':verify()
