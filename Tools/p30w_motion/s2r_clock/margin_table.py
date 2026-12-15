"""A separate tally from archived simulated observations and truth labels."""
from collections import defaultdict
from pathlib import Path
import math,sys
from .hold_replay import csv_read,need
from .hold_age import save


def summarize(rows):
    valid=sum(int(x['valid']) for x in rows)
    result=dict(total=len(rows),valid=valid,invalid=len(rows)-valid)
    for row in rows:
        need(int(row['unknown'])==0 and int(row['prior'])>=int(row['current'])>=int(row['both']),'promoted veto')
    for key in ('unknown','prior','current','both'):
        ok=sum(int(x[key]) for x in rows)
        ta=sum(int(x[key])*int(x['valid']) for x in rows)
        result[key+'_eligible']=ok
        result[key+'_fa']=ok-ta
        result[key+'_fr']=valid-ta
    return result


def calculate(rows,split):
    groups=defaultdict(list)
    for row in rows:
        k=(row['profile'],row['model'],int(row['mirror'])) if split else (row['profile'],'combined',0)
        groups[k].append(row)
        obs=float(row['current_obs'])
        predicted=int(bool(int(row['prior'])) and obs<=4.4-90.e-5/math.pi)
        need(predicted==int(row['current']),'bound not independently reproduced')
        need(int(row['valid'])==int(float(row['true_deg'])<=5.),'not isolated to heading')
    output=[]
    for (profile,model,reflected),sub in groups.items():
        inside=max(max(abs(float(r[k])) for k in ['bias','bias_at_exposure']) for r in sub)<=.6
        result=summarize(sub)
        if inside:
            need(result['current_fa']==result['both_fa']==0,'failure inside declared assumption')
        output.append(dict(model=model,mirror=reflected,profile=profile,within=int(inside),**result))
    return output


def run(out,mode):
    a=calculate(csv_read(out/'十二轨迹.csv'),False)
    b=calculate(csv_read(out/'双向逐拍.csv'),True)
    save(out,'主表.csv',a,mode)
    save(out,'逐拍对照.csv',b,mode)
    print(mode,len(a),len(b))
    for matrix in (a,b):
        for x in matrix:
            if x['model']=='sr9' or x['mirror']!=0:continue
            print(*(x[k] for k in ['model','profile','valid','invalid','prior_fa','prior_fr','current_fa',
                    'current_fr','both_fa','both_fr']))


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
