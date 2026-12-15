"""Separate scoring process. Ground truth is first loaded here."""
from math import hypot,sin,cos,degrees,atan2
from pathlib import Path
import numpy as np
import sys,csv,json
from s2r_scenecam.world import pose_at
from .localize import pose,xyh,Room,LIGHTS
from .localize_input import extract,base,save,sha,require

def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def errors(est,actual):
    dx=est[0]-actual[0];dy=est[1]-actual[1];h=est[2]-actual[2]
    return float(1000*hypot(dx,dy)),abs(degrees(atan2(sin(h),cos(h))))

def main(folder):
    require(sha(folder/'精化.csv')=='1fd10f7ae72df5b173ffbac8a64d9e9770bebddef2ba2be80f8c53b53ced1477','predictions')
    frozen=read(folder/'匹配.csv')
    fitted=read(folder/'精化.csv')
    out=[];meta=[]
    for group in base.GROUPS:
        key,scene,anchor,im,path=extract(group)
        j=(key['exposure_ms']+4)//20
        k=key['review_ms']//20
        with np.load(path) as f:
            q=f['plant'][:,:7]
            obs=f['observations'][k]
        require(int(obs[0])==key['review_ms'] and int(obs[15])==key['seq'] and not obs[17],'graph')
        actual=pose_at(q[j-2],q[j-1],1)
        require(np.array_equal(Room(scene).frame(actual,1),im),'exposure rendering')
        then=xyh(actual)
        now=xyh(q[k-1])
        measured=obs[2:5]
        hold_delta=errors(then,now)
        meta.append(dict(group=group,anchor=anchor,at_exposure=then,at_review=now,measured=measured.tolist(),
                    move_mm=hold_delta[0],move_deg=hold_delta[1]))
        def estimate(row):
            delta=tuple(float(row[k]) for k in ('dx','dy','yaw','height','pitch','roll'))
            return xyh(pose(scene['size'][0],anchor,delta))
        def append(method,power,est,value=None,margin=None):
            at=errors(est,then);final=errors(est,now)
            out.append(dict(group=group,method=method,power=power,x=est[0],y=est[1],yaw_deg=degrees(est[2]),
                at_image_mm=at[0],at_image_deg=at[1],at_review_mm=final[0],at_review_deg=final[1],
                correlation=value,vs_alternate=margin))
        append('nominal',None,anchor)
        append('observed_at_review',None,measured)
        for power in LIGHTS:
            def inside(r):return r['group']==group and float(r['power'])==power
            ref,=[r for r in frozen if inside(r)]
            append('first',power,estimate(ref),float(ref['best_score']))
            candidates=sorted([r for r in fitted if inside(r)],key=lambda r:-float(r['score']))
            a,b=candidates
            margin=float(a['score'])-float(b['score'])
            append('refined',power,estimate(a),float(a['score']),margin)
            append('alternate',power,estimate(b),float(b['score']))
    save(folder/'评分.csv',out)
    summary=dict(device=False,review='REVIEW',motion_allowed=False,new_frames=3,site='Z426',scene='s2r_lighting.scene.Room',
        truth_used_for_fit=False,checks=meta,files={p.name:sha(p) for p in sorted(folder.glob('*.csv'))},
        main=[r for r in out if r['power'] in (None,1.25)])
    with (folder/'摘要.json').open('x') as f:json.dump(summary,f,indent=2,ensure_ascii=False,allow_nan=False)
    print('MATCH scores',len(out),len(meta))
if __name__=='__main__':main(Path(sys.argv[1]))
