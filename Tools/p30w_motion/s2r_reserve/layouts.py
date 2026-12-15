"""Frozen layout generator using only static geometry. No rollout-derived scene selection."""
import random,json,sys
from pathlib import Path
from s2r_frontier import map_verify as verify,map_build as gen
from s2r_recovery.layouts import footprint
from s2r_mission.branch import csv_out
from s2r_rgb.inputs import write,require,sha
from s2r_arrival.long_route import O

OLD=O/'视觉/停车航向01'
FILES=(OLD/'提前修正/simA/sync100/late/45/normal/normal/bounded/地图.json',OLD/'双地面/设计.json')
FAMILIES=('灌装等候','回箱分拣','料架盘点','检验缓冲','小件烘干','包装复秤')
TEST=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_reserve/main'
def previous():
    return {**json.loads(FILES[0].read_text()),**json.loads(FILES[1].read_text())['sites'],**json.loads((O/'视觉/交付余量01/地图/地图.json').read_text())}

def build():
    old=previous()
    normalized={verify.normalized(r) for r in old.values()}
    hashes={footprint(r) for r in old.values()}
    require(len(hashes)==200,'reference')
    out={};headers=[];tasks=[]
    rng=random.Random(5621074)
    for attempt in range(4500):
        j=len(out)
        family=FAMILIES[j%6];label=family+('东区','西区','南区','北区')[j//6]
        name='N'+str(401+j)
        rects=[]
        n=3+(j%5)
        for i in range(120):
            w,h=rng.randint(3,9),rng.randint(3,11)
            x,y=rng.randint(19,39-w),rng.randint(5,35-h)
            if all(x+w<=a or x>=c or y+h<=b or y>=d for a,b,c,d,_ in rects):
                rects.append((x,y,x+w,y+h,rng.randint(5,11)))
            if len(rects)==n:break
        if len(rects)!=n:continue
        boxes=list(map(gen.metric,rects))
        spec=dict(id=name,name=label,label=label,family=family,challenge='经过动态检测区后绕开错列设备，三站巡检返航',
              boxes=boxes,size=[9,8],start=[1.2,4.0],hash=gen.footprint([9,8],boxes),
              occupied_m2=sum((c-a)*(d-b) for a,b,c,d,_ in rects)/25,duplicate='')
        key,shape=footprint(spec),verify.normalized(spec)
        if key in hashes or shape in normalized:continue
        for a,b,c,d in gen.candidates(j):
            if a!=spec['start'] or min(gen.clearance(spec,p) for p in [a,b,c,d])<.95: continue
            spec.update(points=[b,c,d])
            try:
                score=gen.assess(spec)
            except ValueError as ex:
                if str(ex)!='no route':raise
                continue
            if score['blocked']>=2 and 14<=score['tasks']<=30 and score['length_m']<=32:
                head,moves=verify.inspect_scene(name,spec)
                if moves[0]['length_m']<1.15 or moves[0]['x1']<2.2:continue
                head['grid_cm']=key
                out[name]=spec;headers.append(head);tasks+=moves
                hashes.add(key);normalized.add(shape)
                break
        if len(out)==24:break
    require(len(hashes)==224 and len(out)==24,'generated '+str(len(out)))
    return out,headers,tasks

def main(out):
    maps,rows,tasks=build()
    out.mkdir()
    write(out/'地图.json',maps)
    csv_out(out/'布局.csv',rows)
    csv_out(out/'分段.csv',tasks)
    print('layouts, tasks, static length, min margin',len(maps),len(tasks),sum(r['length_m'] for r in rows),min(r['clear_m'] for r in rows),sha(out/'地图.json'))

if __name__=='__main__':main(Path(sys.argv[1]))
