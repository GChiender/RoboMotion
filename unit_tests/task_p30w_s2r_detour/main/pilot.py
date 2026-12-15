from s2r_detour.score import *
from traceback import print_exc
cfg,model=corrected.design()
for s,k,folder in [('N412','avoid_later12','复验'),('N411','avoid_matched','巡检'),('N412','front_matched','巡检'),('N412','avoid_clear','巡检'),('N414','broad_matched','巡检')]:
 root=HERE/folder
 f=root/k/'lookout'/(s+'-run.json')
 if not f.exists():continue
 try:
  r=one((root,cfg,model,[s,k,'lookout'],load(f)))[0][0]
  print(s,k,[r[v] for v in ['gap_mm','strict','high_ms','overlap_ms','reset_count','episodes','band_min_m','joint']])
 except Exception:print_exc()
