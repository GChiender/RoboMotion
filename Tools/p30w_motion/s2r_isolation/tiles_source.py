"""Pinned offline camera sources. Calibrate solely from B/video2 before opening D."""
from pathlib import Path
import os,json,sys
import numpy as np
import cv2
from s2r_interleave.repeat_real import frame,resize,key
from s2r_interleave.repeat_sim import ROOT,BASE,check,digest,write,rows
from s2r_interleave.repeat_source import B,D,PINS
from .tiles import cells,change,score,windows,calibrate

TESTS=BASE.parents[1]/'unit_tests'
PRIOR=TESTS/'task_p30w_s2r_interleave/repeat/正式'
RAY=TESTS/'task_p30w_s2r_rate/ray/正式/帧号.csv'
HERE=TESTS/'task_p30w_s2r_isolation/tiles'
LEDGER=ROOT/'视觉/图像交付核对01/原片.csv'
B_JPEG=B/'同步影像/video2/0000001.mjpg'
B_INDEX=B_JPEG.with_suffix('.jsonl')
INPUTS={
 B_JPEG:PINS[B_JPEG],B_INDEX:PINS[B_INDEX],LEDGER:PINS[LEDGER],
 RAY:'7b8f544e965c1a6a858c2ae424a96998b39f359de92db46e8c736767accdcd63',
 PRIOR/'注入.csv':'03683d94157cc1f6669e29b3855d567ebbd167a9718bf33f5397e4b5f9766ed2',
 PRIOR/'逐帧.csv':'39fc5db2ad74824e09b102ef5dbc60faa38dbc017e6582f87fea9d82327b9b1c',
 PRIOR/'静止.csv':'44f1b4173d40a65ea6188c14380e35af85b82f1a0570e6394771c39759b0d70a',
 BASE/'s2r_interleave/repeat.py':'3456988e69c0aa1321848774b06f8c510e104b8e904fd5ebd3e33839c2fca0e2',
 BASE/'s2r_interleave/repeat_real.py':'fb829b1ce6000c200c0f3f11c6b18d1aaee6c22ad2be204166a92f7fa145bee7',
 BASE/'s2r_interleave/repeat_sim.py':'349e1c64bc5b207d4961964a21072fe77acd819d0d5a9aae530d2031d12db38e',
 BASE/'s2r_interleave/repeat_source.py':'2f7a7e8806ac670763ce34a2855c3ffe923077d519d48b59f848066afa6a468c',
 BASE/'s2r_unified/real_long.py':'d4c5efb416a0191a602fe90f8c2ecc17c586e44029f72605e8abf3e790f46707'}
MODES=('raw','mini')

def setup():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    check(os.sched_getaffinity(0)<=set(range(28,32)),'use taskset -c 28-31')
    check(cv2.getNumThreads()==1 and not cv2.ocl.useOpenCL(),'CPU only')

def verify_sources(src):
    for f in src:
        check(f.resolve()==f and digest(f)==INPUTS[f],f)

def b_rows():
    table=[json.loads(x) for x in B_INDEX.read_text().splitlines()]
    check(len(table)==864 and len({x['boot_id'] for x in table})==1 and all(
          r['sequence']==j+1 and r['epoch']==1 for j,r in enumerate(table)),'B first chunk')
    return [dict(seq=x['sequence'],raw_ns=x['v4l2_mono_ns'],host_ns=x['host_rx_mono_ns'],
                 board_ns=x['board_unix_ns'],offset=x['offset_bytes'],length=x['length_bytes'],
                 segment=1) for x in table]

def image(group,r):
    part,camera=group.split('_')
    f=(B if part=='B' else D)/'同步影像'/camera/f"{r['segment']:07d}.mjpg"
    check(f.resolve()==f,'file')
    return frame(f,r,part)

def timings(table):
    return [(r['seq'],r['raw_ns'],r['host_ns']) for r in table]

def triplets(table,values):
    diffs=[change(a,b) for a,b in zip(values,values[1:])]
    return {i:score(diffs[i-2],diffs[i-1]) for i in windows(timings(table))}

def fit(folder):
    setup()
    verify_sources((B_INDEX,B_JPEG))
    group='B_video2'
    table=b_rows()
    data={mode:[] for mode in MODES}
    for meta in table:
        _,im=image(group,meta)
        data['raw'].append(cells(im,'raw'))
        data['mini'].append(cells(resize(im),'mini'))
    fixed=[]
    for mode in MODES:
        t=triplets(table,data[mode])
        check(len(t)==862,'continuous B')
        g,l=calibrate(group,list(t.values()))
        fixed.append(dict(stream=group,mode=mode,n=len(t),median_limit=g,local_limit=l,
                          feature_sha256=digest(Path(__file__).with_name('tiles.py'))))
    write(folder/'阈值.csv',fixed)
    print(fixed)

def sources():
    verify_sources(INPUTS)
    yield 'B_video2','low',b_rows()
    turn=rows(RAY)
    ledger=rows(LEDGER)
    low=rows(PRIOR/'逐帧.csv')
    for cam in ['video2','video0']:
        group='D_'+cam
        idx={int(r['seq']):{k:int(r[k]) if k!='sha256' else r[k] for k in
             ('seq','raw_ns','board_ns','host_ns','segment','offset','length','sha256')}
             for r in ledger if r['camera']==cam}
        selected=[idx[int(r['seq'])] for r in low if r['stream']==group]
        check(len(selected)==288,'D low')
        yield group,'low',selected
        which=sorted(int(r['seq']) for r in turn if r['camera']==cam)
        check(len(set(which))==len(which) and not set(which).intersection(
              x['seq'] for x in selected),'overlap')
        check(all(r['sha256']==idx[int(r['seq'])]['sha256'] and
              int(r['board_ns'])==idx[int(r['seq'])]['board_ns']
              for r in turn if r['camera']==cam),'D turn identity')
        pieces=np.split(which,np.flatnonzero(np.diff(which)>1)+1)
        check(len(pieces)==4,'4 turns')
        for n,part in enumerate(pieces,1):
            yield group,f'turn{n}',[idx[i] for i in part]

if __name__=='__main__':
    fit(Path(sys.argv[1]))
