"""Post-hoc spatial sensitivity on the same frozen D1/D2 rows. No recalibration."""
import json,sys
from pathlib import Path
import numpy as np
from s2r_initial.optic import decode,shift
from .image_run import validate,inputs,source,assess,offline,table,batches,C,EDGES

BANDS=['upper','middle','lower']
LOCK='64d853cbedd4a6df30ffe4a471b8c274bb1f5fbde82097ab5980b1e7dd762d6a'


def bands(a,b):
    out=[]
    for y in [32,76,120]:
        view=np.zeros_like(a)
        view[y-16:y+16]=a[y-16:y+16]
        out.append(shift(view,b))
    return out


def main(root):
    lock=json.loads((root/'D1冻结.json').read_text())
    validate(lock['data'],LOCK)
    assert lock['sha256']==LOCK and lock['data']['source']==source()
    pairs,_=batches()
    rows=[];summary=[]
    for split in ['D1','D2']:
        ch,_g,_info=inputs(split)
        for j,c in enumerate(C):
            d=ch[c]
            ref=decode(pairs[d['seq'][0]-1][j])
            all_rows=[]
            for k,i in enumerate(d['seq']):
                img=decode(pairs[i][j])
                dx,n=shift(ref,img)
                if dx!=d['dx'][k] or n!=d['n'][k]:raise ValueError('different optical displacement')
                vals=bands(ref,img)
                all_rows.append(vals)
                row=dict(split=split,camera=c,seq=i,region=d['labels'][k])
                for key,(val,count) in zip(BANDS,vals):
                    row[key+'_deg']=val*360/d['scale'] if count>=2 else None
                    row[key+'_support']=count
                rows.append(row)
                ref=img
            values=np.asarray(all_rows)
            common=np.all(values[:,:,1]>=2,axis=1)
            fixed=lock['data']['fixed'][c]
            for label in ('edge',*EDGES,'all'):
                mask=d['mask'][label]
                included=mask&common
                for tag,x in zip(['full',*BANDS],[d['x'],*(values[:,:,0].T*360/d['scale'])]):
                    meta=dict(split=split,camera=c,region=label,band=tag,total=int(mask.sum()),paired=int(included.sum()))
                    if included.any():meta.update(assess(d['p'][:,included],x[included],fixed))
                    summary.append(meta)
                    if label=='edge':print(split,c,tag,meta['paired'],meta['total'],meta.get('profile_min_ms'),
                           meta.get('zero_rmse_deg'),meta.get('locked_rmse_deg'))
    table(root/'分区位移.csv',rows)
    table(root/'分区敏感度.csv',summary)


if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]))
