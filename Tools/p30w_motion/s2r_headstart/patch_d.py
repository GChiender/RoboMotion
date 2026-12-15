"""Paired native packets and 96x54 pixels on historical D rear video."""
from pathlib import Path
import sys
from hashlib import sha256
from PIL import Image
import numpy as np
from .patch_jpeg import packet,decode
from .patch_case import diagnose,ORDER,KINDS,NEGATIVE
from .patch_confirm import strict
from .patch_source import TESTS
from .patch_z import confirm
from s2r_interleave.repeat_source import ROOT,D,rows,verify_window,data_d,digest,check
from s2r_interleave.repeat_sim import write

SOURCES={
 ROOT/'备份/全场母源.npz':'fe7e07b83c778f34dc595aca6110cf9f634051732aecec8b56cf3f40cf7e87f3',
 ROOT/'视觉/图像交付核对01/原片.csv':'15f3fc676b4a97f0484fe24704fa9b3d99db3d6b48ed402afbad61cd40177280',
 TESTS/'task_p30w_s2r_rate/ray/正式/帧号.csv':'7b8f544e965c1a6a858c2ae424a96998b39f359de92db46e8c736767accdcd63',
 Path(__file__).parents[1]/'s2r_interleave/repeat_source.py':'2f7a7e8806ac670763ce34a2855c3ffe923077d519d48b59f848066afa6a468c'}

def raw(r):
    file=D/'同步影像/video0'/('%07d.mjpg'%int(r['segment']))
    check(file.resolve()==file,file)
    with file.open('rb') as f:
        f.seek(int(r['offset']))
        b=f.read(int(r['length']))
    check(sha256(b).hexdigest()==r['sha256'],'video frame')
    return b

def sources(folder):
    confirm()
    for f,h in SOURCES.items():check(digest(f)==h,f)
    master,ledger,times,source=SOURCES
    table={int(x['seq']):x for x in rows(ledger) if x['camera']=='video0'}
    _,_,s=data_d(28864033771)
    t0=int(s[0][0])+300000000000;t1=t0+28864033771
    status=verify_window('D',(t0,t1),s)
    check(status['imu_peak']<=.02 and status['cmd_peak']==0 and status['imu_gap_ms']<10 and
          status['cmd_gap_ms']<100 and status['state_gap_ms']<4,'D low evidence')
    write(folder/'实拍近静止.csv',[status])
    write(folder/'实拍来源.csv',[dict(file=str(f),sha256=h) for f,h in SOURCES.items()])
    yield 'still',[x for x in table.values() if t0<=int(x['board_ns'])<=t1],8
    seq=[]
    for r in rows(times):
        if r['camera']=='video0':
            j=int(r['seq'])
            check(table[j]['sha256']==r['sha256'],'turn ids')
            seq.append(j)
    seq.sort()
    blocks=np.split(seq,np.where(np.diff(seq)>1)[0]+1)
    check(len(blocks)==4,'four turns')
    for n,block in enumerate(blocks,1):
        yield f'turn{n}',[table[j] for j in block],2

def cases(x,kind,q):
    if kind=='held':return [x[0]]*8
    if kind=='clean':return list(x)
    source=[x[0]]*8 if kind in ('ordered','random') else list(x)
    if kind in ('upper','center','combined'):
        source=[]
        for im in x:
            y=im.copy()
            if kind=='center':y[270:450,480:800]=x[0,270:450,480:800]
            else:y[:533]=x[0,:533]
            source.append(y)
    return source

def run(folder):
    results=[];frames=[]
    for part,table,n in sources(folder):
        check(np.all(np.diff([int(r['seq']) for r in table])==1),'D interval')
        print(part,len(table),n,flush=True)
        for k in np.linspace(0,len(table)//8-1,n,dtype=int):
            group=table[k*8:k*8+8]
            frames.extend([dict(part=part,**{key:r[key] for key in
                          ['seq','sha256','raw_ns','board_ns','host_ns','dequeue_ns']}) for r in group])
            seq=int(group[0]['seq'])
            r=np.zeros((8,13))
            r[:,1]=np.arange(seq,seq+8)
            r[:,0]=[(int(m['host_ns'])-int(group[0]['host_ns']))/1e6 for m in group]
            r[:,2]=[(int(m['raw_ns'])-int(group[0]['raw_ns']))/1e6 for m in group]
            original=[raw(m) for m in group]
            x=np.stack([decode(b) for b in original])
            check(x.shape==(8,720,1280,3),'D shape')
            q=np.random.default_rng([6303,seq]).choice(np.arange(32,97),8,replace=False)
            for kind in KINDS:
                src=cases(x,kind,q)
                quality=ORDER if kind.startswith('ordered') else q
                if kind=='clean':data=original;visible=src
                elif kind=='held':data=[original[0]]*8;visible=src
                elif kind in ('upper','center'):data=[];visible=src
                else:
                    data=[packet(a,k) for a,k in zip(src,quality)]
                    visible=[decode(b) for b in data]
                mini=np.stack([np.array(Image.fromarray(a).resize((96,54),Image.Resampling.BOX)) for a in visible])
                cue=diagnose(mini,r,data)
                post=strict(mini,r,data)
                def board(idx):
                    return None if idx is None else (int(group[idx]['dequeue_ns'])-int(group[0]['raw_ns']))/1e6
                results.append(dict(part=part,serial=seq,kind=kind,positive=int(kind not in NEGATIVE),
                       available=int(bool(data)),quality='-'.join(map(str,quality)) if kind not in ('clean','held') and data else '',
                       first_rgb=int(cue['rgb'] is not None),first_packet=int(cue['packet'] is not None),
                       rgb_ms=board(cue['rgb']),packet_ms=board(cue['packet']),
                       min_conflict=cue['min_conflict'],complete=post['complete'],local=post['local'],
                       whole=post['whole'],zone=post['zone'],cue=post['cue'],cue_ms=board(5) if post['cue'] else None))
    write(folder/'实拍.csv',results)
    write(folder/'实拍帧.csv',frames)

if __name__=='__main__':run(Path(sys.argv[1]))
