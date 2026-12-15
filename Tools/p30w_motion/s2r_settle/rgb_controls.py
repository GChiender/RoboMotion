"""Independent archived synthetic RGB control, raw attitude-independent camera sensitivity."""
import hashlib,csv,json,sys
from pathlib import Path
from collections import Counter
from contextlib import closing
import numpy as np
from PIL import Image
from .rgb_read import interpret,digest,require,write,put,jsonl,idx,OLD_SOURCE
from .rgb_drive import csvrows,Gate,STEP,Dispatch,signal,Evidence,probe

SIM='b890ea08ce20d991266fd321c6c35592ab5fcb9f1a7c9b5cf45d03aa1b45aa66'

def synthetic(dest):
    folder=dest.parent/'全图制动01'
    manifest=folder/'SHA256SUMS'
    require(digest(manifest)==SIM,'control manifest changed')
    lock={s[68:]:s[:64] for s in manifest.read_text().splitlines()}
    output=[]
    for f in sorted((folder/'clean').glob('*/trace.npz')):
        log=f.with_name('review.json')
        require(all(digest(k)==lock[str(k.relative_to(folder))] for k in (f,log)),'control evidence changed')
        start=json.loads(log.read_text())['start']
        with np.load(f) as z:
            pairs=z['pairs'];images=z['images']
        require(images.shape==(16,54,96,3),'count')
        offsets=[0,*[start+v for v in [0,120,600,740,1400,2180,2280]]]
        for k,frame in enumerate(images):
            cam=k%2
            t=offsets[k//2]
            serial=(t+80)//20
            a=pairs[2*serial+cam]
            decision=interpret(Image.fromarray(frame))
            require((serial,cam,t-4*cam,decision,1)==tuple(a[[0,1,2,4,5]]),'synthetic marker disagreement')
            output.append(dict(run=f.parent.name,point=k//2,camera=cam,stamp=int(a[2]),flag=decision,
                     pixels_sha256=hashlib.sha256(frame.tobytes()).hexdigest()))
    require(len(output)==1920 and len({r['run'].split('_')[0] for r in output})==60,'control matrix')
    write(dest/'synthetic.csv',output)
    return dict(frames=len(output),unique_pixels=len({r['pixels_sha256'] for r in output}),
                flags=Counter(r['flag'] for r in output),sites=60,runs=120,manifest=SIM)

def timing(dest):
    source=dest.parent/'本台图像时序01'
    rows=jsonl(source/'full.jsonl')
    events=[(int(e['at_ns']),e['kind']) for e in csvrows(source/'faults.csv')]
    initial=rows[0]['ready_ns']
    ticks=csvrows(dest/'ticks.csv')
    gate=Gate(rows,'early',events)
    aliases=[];fresh=[]
    with closing(Dispatch('range-control',':memory:')) as graph:
        for k,v in enumerate(ticks):
            now=initial+k*STEP
            d=gate.tick(now,True)
            require(now==initial+int(v['ms'])*1000000 and not d['admit'] and d['invalid'],'whole-tape control')
            require(int(v['n'])==len(d['full']) and int(v['alerts'])==len(d['alerts']) and
                    int(v['faults'])==len(d['telemetry']),'lost event')
            fresh.extend(d['full'])
            if k%10==0:
                result=graph.tick(k*20,True,**signal(Evidence(d['block'],d['person'],False,not d['invalid']),True))
                aliases.append(result['status'])
                require(not result['permit'],'false permit')
    require(fresh==list(range(5301)),'all frames')
    return dict(ticks=len(ticks),calls=len(aliases),status=Counter(aliases),permits=0)

def probe_views(dest,source):
    views=csvrows(dest/(source+'.csv'))
    combos=csvrows(dest/(source+'_probe.csv'))
    groups=['C'] if source=='C' else ['D','before','main','after','D27','D27_boundary']
    answer={}
    for tag in groups:
        g=[r for r in combos if tag==source or r['region']==tag]
        def yes(k):return sum(int(r[k]) for r in g)
        def alone(k,o):return sum(int(r[k]) and not int(r[o]) for r in g)
        answer[tag]=dict(n=len(g),marker=yes('marker'),nearest=yes('nearest'),alarm=yes('alarm'),person=yes('person'),
                  both=sum(int(r['rear']) and int(r['front']) for r in g),
                  only_video0=alone('rear','front'),only_video2=alone('front','rear'),
                  alarm_not_marker=alone('alarm','marker'),marker_not_alarm=alone('marker','alarm'),
                  risk_not_marker=alone('person','marker'),
                  snapshot_eligible=sum(r['isolated']=='ACCEPTED' for r in g))
    if source=='C':
        dt=[]
        for x,y in zip(views[::2],views[1::2],strict=True):
            def raw(z):
                return idx(OLD_SOURCE/'同步影像'/z['camera']/('%07d.jsonl'%int(z['segment'])))[int(z['idx'])]
            a,b=raw(x),raw(y)
            require(a['boot_id']==b['boot_id'] and x['pair']==y['pair'],'unmatched historical pair')
            dt.append(abs(a['v4l2_mono_ns']-b['v4l2_mono_ns']))
        answer['C']['max_pair_ms']=max(dt)/1e6
        for group in ('obstacle','occupied','clear','union'):
            g=[r for r in views if (int(r['obstacle']) or int(r['occupied']))] if group=='union' else [
                r for r in views if int(r[group])]
            answer['C_'+group]={k:sum(int(r[k])!=0 for r in g) for k in ('alarm','marker','nearest')}
            answer['C_'+group]['n']=len(g)
    return answer

def main(dest):
    result={'synthetic':synthetic(dest),'whole_virtual_range':timing(dest),
            **probe_views(dest,'C'),**probe_views(dest,'D')}
    put(dest/'controls.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
