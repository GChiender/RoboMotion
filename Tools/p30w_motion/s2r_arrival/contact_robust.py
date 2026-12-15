"""As a sensitivity check re-solve each tilted footprint's own impulse limits."""
from pathlib import Path
import sys
import numpy as np
from . import contact_force as f, contact_bounds as b,contact_check as c

def main(out):
    rows=[]
    for e in range(1,5):
        with np.load(out/f'C{e}.npz')as z:
            for i,d in enumerate(f.grid()):
                data={'wire':z['wire'if not i else f'{i}_wire'],'ti':z['ti'],
                      '0_loads':z[f'{i}_loads'],'0_measH':z[f'{i}_measH']}
                scores=list(b.score(data,e,4,{}))
                row=scores[2]
                assert row['mode']=='linear'
                rows.append(dict(idx=i,roll_delta=d[0],pitch_delta=d[1],**row))
    c.write(out/'姿态约束.csv',rows)
    for i in range(17):
        q=[x['unexplained'] for x in rows if x['idx']==i]
        print(i,' '.join('%.4f'%x for x in q))
if __name__=='__main__':main(Path(sys.argv[1]))
