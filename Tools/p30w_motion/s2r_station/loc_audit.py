"""Negative controls and leave-one-map-out sensitivity only. No estimate changes."""
from pathlib import Path
import json,sys
from collections import Counter
import numpy as np
from .loc_frames import save,read,extract,require,SITES,GROUPS,old,sha
from .loc import select,target,Reject

def nuisance(g):
    data=extract('Z426',g)
    imgs=data['images']
    with np.load(data['path']) as z:raw=z['pairs']
    when=data['info']['review_ms'];end=data['info']['last_seq']
    outcomes=[]
    for kind in ('fresh','duplicate','low_texture','wrong_frame','lost','future','invalid','all_old_pixels'):
        p=raw.copy();im=imgs.copy()
        if kind=='duplicate':im[3]=im[2]
        if kind=='low_texture':im[0]=127
        if kind=='wrong_frame':im[2]=im[2,::-1]
        if kind=='lost':p=p[p[:,0]!=end-1]
        if kind=='future':p[p[:,0]==end,3]=when+1
        if kind=='invalid':p[(p[:,0]==end-2)&(p[:,1]==1),4]=2
        if kind=='all_old_pixels':
            archive,=(old.MAIN/g).rglob('Z426-rgb.npz')
            require(sha(archive)==data['info']['rgb'],'archive mismatch')
            with np.load(archive,allow_pickle=False) as f:
                clock=f['clock'];rgb=f['rgb']
                ii=np.where((clock[:,1]==1)&(clock[:,0]<=data['clocks'][0]['rear_ms']-96))[0][-5:]
                im=rgb[ii]
        try:
            rear=select(p,when)
            require(len(rear)==5,'clock')
            target(im)
            status='eligible'
        except Reject as e:status=str(e)
        outcomes.append(dict(group=g,mode=kind,status=status))
    return outcomes

def main(root):
    dest=root/'正式'
    new=read(dest/'评分时钟.csv')
    prior=read(root/'开发/帧时钟.csv')
    rows=read(dest/'评分.csv')
    checked=read(dest/'匹配.csv')
    controls=[r for g in GROUPS for r in nuisance(g)]
    save(dest/'对照.csv',controls)
    inventory=[]
    for skip in SITES:
        for arm in ('grid1','joint1','joint5'):
            sub=[r for r in rows if r['site']!=skip and r['method']==arm and r['review_mm']]
            item=dict(omitted=skip,arm=arm,n=len(sub))
            for col in ('review_mm','review_deg'):
                item[col+'_p50'],item[col+'_p95']=np.percentile([float(r[col]) for r in sub],[50,95])
            inventory.append(item)
    save(dest/'删一图.csv',inventory)
    target_rows=[r for r in checked if r['method']=='joint5' and r['dx']]
    by_hash=lambda data:{r['sha256'] for r in data}
    evidence=dict(available=len(target_rows),unique=len(by_hash(new)),overlap=len(by_hash(new)&by_hash(prior)),
        light_flips=sum(min(float(r['bright']),float(r['dark']))<=0 for r in target_rows),
        leave_frame_flip=sum(float(r['jack'])<=0 for r in target_rows),
        worst_gap=min(float(r['margin']) for r in target_rows),
        fault_controls={k:dict(Counter(x['status'] for x in controls if x['mode']==k)) for k in sorted({x['mode'] for x in controls})})
    with (dest/'稳健性.json').open('x') as f:json.dump(evidence,f,ensure_ascii=False,indent=2)
    print('MATCH diagnostics',evidence)

if __name__=='__main__':main(Path(sys.argv[1]))
