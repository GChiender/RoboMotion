from s2r_rate.load_run import *
def launch(key):
    data=window(key)
    r,a=data[:2]
    z,state,prev=predict('D1' if key.startswith('D') else key,r,a,{0})
    world=state['world']
    quiet=load_static.quiet(key,data,world)
    out=[]
    for mm in OFFSETS:
        with shifted(world.model,mm):
            out+=load_static.evaluate(key,world,quiet,mm)
    return out
with ProcessPoolExecutor(3) as pool:
    rows=[r for group in pool.map(launch,PROBES) for r in group]
load_static.rank(rows)
for q in rows:
    if q['best']:
        print(q['clip'],q['contact'],q['torque'],q['offset_mm'],q['error'],q['base'],q['spread_med'],q['min_normal'],q['min_margin'])
