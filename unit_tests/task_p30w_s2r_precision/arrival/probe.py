from s2r_precision.arrival_score import *
o,root=map(Path,sys.argv[1:])
data,src,cam,prior,ref=paths(o)
g.d.offline()
maps=load(src/'全部地图.json')
for rec in load(root/'运行.json')[:6]:
    a,*rest=run((root,ref,cam,maps,14674,rec['site'],rec['mode'],rec));print(a[0]['site'],a[0]['mode'],a[0]['min_deg'],flush=True)
