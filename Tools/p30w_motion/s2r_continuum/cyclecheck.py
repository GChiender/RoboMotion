"""An auxiliary same-JPEG comparison. It never changes the registered matched-history grade."""
from pathlib import Path
import sys
from .core import read,save,HERE,PARENT,sha,require
from s2r_headstart.pins import FRESH

def audit(rows,ref,n):
    if not (0<n<len(ref)<len(rows)) or len({r['seq'] for r in ref[:n]})!=n:
        raise ValueError('coverage')
    table=[]
    keys=['terminal0','terminal2','detail0','detail2','crops']
    flags=['first0_alarm','first2_alarm','full0_alarm','full2_alarm']
    for i in range(n,len(rows)):
        j=i%n
        r,y=rows[i],ref[j]
        if r['seq']!=y['seq']:raise ValueError('source order')
        changes={k:int(r[k]!=y[k]) for k in keys}
        table.append(dict(seq=i+7,reference=j+7,jpeg=r['seq'],cycle=i//n,
            segment='prefix' if i<len(ref) else 'suffix',flags=sum(r[k]!=y[k] for k in flags),**changes))
    def total(segment):
        group=[r for r in table if r['segment']==segment]
        both=lambda k:sum(not (r[k+'0'] or r[k+'2']) for r in group)
        return dict(segment=segment,pairs=len(group),comparable_history=0,both_terminal=both('terminal'),
                    both_detail=both('detail'),**{k:sum(r[k] for r in group) for k in keys+['flags']})
    return table,[total(s) for s in ('prefix','suffix')]

def build(out):
    ref=PARENT/'实测/整场.csv'
    require(sha(ref)==FRESH,'original')
    a,b=audit(read(HERE/'长测/整场.csv')[8:],read(ref)[8:],5301)
    out.mkdir()
    save(out/'同图.csv',a)
    save(out/'小计.csv',b)
    print(b)
if __name__=='__main__':build(Path(sys.argv[1]))
