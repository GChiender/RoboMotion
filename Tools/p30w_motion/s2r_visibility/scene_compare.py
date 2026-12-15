"""Compare anonymous frozen outputs at a repeat yaw versus opposite-yaw controls."""
import sys,json,csv,hashlib,math
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
import cv2
from s2r_rgb.fresh import SOURCE,LOCK
from .scene_windows import dump,VISION,save,require,digest,read,D
from .scene_core import nearest,eligible,signed,reason_mask

IMAGES=VISION/'图像交付核对01/原片.csv'
MOTION=VISION/'双摄旋转01'
FINGERPRINTS={IMAGES:'15f3fc676b4a97f0484fe24704fa9b3d99db3d6b48ed402afbad61cd40177280',
      MOTION/'首圈模板.csv':'b4a45822e773eb89ff6cb2f2fc5d848f9a317206fe296d1c173502b6a63c4670',
      MOTION/'D1视觉.csv':'b9ecd645ecddcb55f5ea0ed7b7b4a874f3d6a7c6405c178fd082e7c67124ce53',
      MOTION/'D2视觉.csv':'1a48fe0b91b26b9eb62807913fc59f7c86204edda4c2fca3cd58b397ba0827d8'}

def key(r):return (int(r['seq']),r['camera'])
def csv_rows(p):
    with p.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def norm(x):
    return round(math.hypot(*x),3) if x is not None else None
def level(rows,refs):
    frames=[];human=[]
    for k,x in rows.items():
        seq,cam=k
        rec=refs[k]
        require(x['match1'] and x['match2'] and x['sha256']==rec['sha256'] and x['first']==reason_mask(rec['first'])
             and x['full']==reason_mask(rec['full']) and x['obstacle']==(x['full']&1),'decision changed')
        occ=x['occ']
        require([o['status'] for o in occ]==rec['full']['occupancy'],'person count')
        for j,o in enumerate(occ):
            human.append(dict(seq=seq,camera=cam,idx=j,status=o['status'],reason=o['reason'],side=o['side'],
                   bottom=o['bottom'],ego=x['ego'],ego_match=int(x['ego_match']),
                   raw_px_s=norm(o['raw_motion']),compensated_px_s=norm(o['comp_motion'])))
        frames.append(dict(seq=seq,camera=cam,sha256=x['sha256'],initial=x['first'],final=x['full'],
               floor=x['floor'],box=x['box'],score=x['prob'],obstacle=x['obstacle'],fallback=x['fallback'],
               people=len(occ),uncertain=rec['full']['uncertain'],near=rec['full']['near'],
               uncertain_clipped=sum(int(v['side'] or v['bottom']) for v in occ if v['status']=='uncertain'),
               ego=x['ego'],ego_match=int(x['ego_match'])))
    return frames,human

def extract(rec):
    src=SOURCE/'同步影像'/rec['camera']/('%07d.mjpg'%int(rec['segment']))
    require(src.is_file() and not src.is_symlink(),'file')
    with src.open('rb') as stream:
        stream.seek(int(rec['offset']))
        buf=stream.read(int(rec['length']))
    require(hashlib.sha256(buf).hexdigest()==rec['sha256'],'wrong compressed frame')
    z=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_4)
    require(z.shape==(180,320),'shape')
    return z

def corr(a,b):
    x=a.astype('float64');y=b.astype('float64')
    x-=x.mean();y-=y.mean()
    den=float(np.linalg.norm(x)*np.linalg.norm(y))
    return round(float(np.sum(x*y))/den,5) if den>1e-6 else None

def shift_scores(ref,image):
    # Estimate motion using only the upper/middle band. Lower strip was not used to fit this shift.
    scores=cv2.matchTemplate(image[10:126,16:304],ref[18:118,40:280],cv2.TM_CCOEFF_NORMED)
    _,_,_,(a,b)=cv2.minMaxLoc(scores)
    dx,dy=a-24,b-8
    def region(l,t,w,h):
        return corr(ref[t:t+h,l:l+w],image[t+dy:t+dy+h,l+dx:l+dx+w])
    return dict(dx=dx,dy=dy,edge=int(abs(dx)==24 or abs(dy)==8),top_corr=region(40,18,240,100),
                 middle_corr=region(94,48,132,66),low_corr=region(108,130,104,40))

def compare(storage):
    tbl={key(r):r for r in csv_rows(IMAGES)}
    require(len(tbl)==10602,'images')
    atlas={key(r):r for r in csv_rows(MOTION/'首圈模板.csv')}
    require(len(atlas)==108,'atlas')
    refs={cam:{j:float(atlas[j,cam]['phase']) for j in range(4572,4626)} for cam in ('video0','video2')}
    seen=set()
    @lru_cache(maxsize=1024)
    def frame(seq,cam):
        r=tbl[seq,cam]
        require(r['sha256']==storage[seq,cam]['sha256'],'tape')
        seen.add((seq,cam))
        return extract(r)
    for k,x in atlas.items():
        require(x['sha256']==tbl[k]['sha256'],'atlas')
        frame(*k)
    result=[]
    for period,start,stop in [('D1',4630,4796),('D2',4803,5043)]:
        table={key(r):r for r in csv_rows(MOTION/(period+'视觉.csv'))}
        require(len(table)==(stop+1-start)*2,'period')
        for i in range(start,stop+1):
            cams=['video0','video2']
            phase,support=zip(*[(float(table[i,c]['phase']),int(table[i,c]['support'])) for c in cams])
            ok=eligible(*zip(phase,support))
            for j,c in enumerate(cams):
                query=table[i,c]
                require(tbl[i,c]['sha256']==query['sha256'] and tbl[i,c]['board_ns']==query['board_ns'],'time')
                v=storage[i,c]
                for tag,delta in [('same',0),('opposite',180)]:
                    best=nearest(refs[c],phase[j],delta)
                    gap=abs(signed(phase[j]+delta-refs[c][best]))
                    ref=storage[best,c]
                    s=shift_scores(frame(best,c),frame(i,c))
                    a,b=v['full'],ref['full']
                    result.append(dict(period=period,camera=c,seq=i,kind=tag,ref_seq=best,original_match=int(query['key']),
                        sha256=tbl[i,c]['sha256'],ref_sha256=tbl[best,c]['sha256'],phase=round(phase[j],5),gap_deg=round(gap,6),
                        cross_deg=round(abs(signed(phase[0]-phase[1])),6),support=support[j],paired=int(ok),tight=int(ok and gap<=3),
                        final=a,ref_final=b,scene_diff=int(bool(a&1)!=bool(b&1)),human_diff=int(bool(a&6)!=bool(b&6)),
                        near_diff=int(bool(a&4)!=bool(b&4)),any_diff=int(bool(a)!=bool(b)),score=v['prob'],ref_score=ref['prob'],
                        floor=v['floor'],ref_floor=ref['floor'],box=v['box'],ref_box=ref['box'],**s))
    require(len(seen)==924,'coverage')
    return result

def stats(matches):
    total=[]
    for period in ('D1','D2'):
        for cam in ('both','video0','video2'):
            for kind in ('same','opposite'):
                for tier in ('all','support','paired','tight'):
                    r=[x for x in matches if x['period']==period and x['camera'] in (cam,) + (('video0','video2') if cam=='both' else ())
                         and x['kind']==kind and x.get(tier,1)]
                    out=dict(period=period,camera=cam,kind=kind,tier=tier,n=len(r))
                    for v in ('scene_diff','human_diff','near_diff','any_diff','edge'):
                        out[v]=sum(x[v] for x in r)
                    for v in ('top_corr','middle_corr','low_corr'):
                        vals=[x[v] for x in r if x[v]!=None]
                        out[v+'_med']=round(float(np.median(vals)),5) if vals else None
                    total.append(out)
    return total

def run(path,out):
    cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
    data=json.loads(path.read_text())
    require(data['lock']==LOCK and digest(Path(__file__).with_name('scene_replay.py'))==data['code'],'code')
    for file,h in FINGERPRINTS.items():require(digest(file)==h,file.name)
    rows={key(r):r for r in data['rows']}
    recorded={(r['seq'],v['camera']):v for r in read(D/'gpu.jsonl')[4473:5049] for v in r['views']}
    require(len(rows)==len(data['rows'])==1152 and set(rows)==set(recorded),'coverage')
    frames,human=level(rows,recorded)
    matches=compare(rows)
    report=stats(matches)
    print('counts',len(frames),len(human),len(matches))
    print('ego mismatches',[key(x) for x in frames if not x['ego_match']])
    cases=[]
    for x in matches:
        if x['kind']!='same' or not x['tight'] or not (x['scene_diff'] or x['human_diff']):continue
        i,c=key(x)
        cases.append(dict(period=x['period'],camera=c,seq=i,ref=x['ref_seq'],start=i-3,end=i+3,
             top_corr=x['top_corr'],low_corr=x['low_corr'],diff_static=x['scene_diff'],diff_person=x['human_diff'],
             reference=x['ref_final'],states='|'.join(str(rows[j,c]['full']) for j in range(i-3,i+4))))
    save(out/'主操作逐帧.csv',frames)
    save(out/'人员证据.csv',human)
    save(out/'跨圈复核.csv',matches)
    save(out/'复核汇总.csv',report)
    save(out/'难例.csv',cases)
    dump(out/'模板散列.json',{str(p.relative_to(VISION)):h for p,h in FINGERPRINTS.items()})
    print('cases',len(cases))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
