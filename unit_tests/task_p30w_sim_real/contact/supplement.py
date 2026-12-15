"""Numerical sensitivity of the already evaluated four-reference hypothesis."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from geometry import bundle, build, write, read, sha, dyn, HERE
from replay_support import measure

TAGS=['ref_all_half','ref_j','ref_j_half']


def main(src,root):
    d=root/'补充'
    record=read(root/'index.json')
    if (sha(root/'fixed.json')!=record['fixed_sha256'] or sha(HERE/'replay_support.py')!=record['code_sha256']):
        raise ValueError('drift')
    f=read(root/'fixed.json')
    bot,spec,cfg,study,p,index=bundle(src)
    profile=f['profiles']['ref_all']
    for tag in TAGS:
        item=dict(profile,kind=tag,front_inertia=tag.startswith('ref_j'),
                  step_ns=250000 if tag.endswith('_half') else 500000)
        test=build(bot,spec,p,item)
        with patch.object(dyn,'STEP_NS',item['step_ns']):
            item['fingerprint']=dyn.model_fingerprint(test)
        f['profiles'][tag]=item
    f['main_hash']=sha(root/'index.json')
    d.mkdir(exist_ok=False)
    write(d/'fixed.json',f)
    h=sha(d/'fixed.json')
    (d/'curves').mkdir()
    jobs=[(src,d,c,tag,f) for c in record['table'] for tag in TAGS]
    table={c:{} for c in record['table']}
    with ProcessPoolExecutor(8) as pool:
        for c,k,x in pool.map(measure,jobs):
            table[c][k]=x
    if sha(d/'fixed.json')!=h:
        raise ValueError('drift')
    write(d/'index.json',dict(fixed_sha256=h,code_sha256=sha(Path(__file__)),table=table,joints=list(dyn.JOINTS)))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
