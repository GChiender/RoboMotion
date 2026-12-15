from s2r_watch.evaluate import *
from s2r_watch.missions import HERE
for branch,root,s,k in [('watch','pilot','N411','open'),('control','control','N414','reopen'),('watch','watch','N418','early'),('watch','watch','N411','after')]:
 cfg,model=design(branch)
 path=HERE/root
 item=load(path/k/'lookout'/(s+'-run.json'))
 r=one((path,cfg,model,[s,k,'lookout'],item,branch))[0][0]
 print(r['site'],r['reason'],r['passed'],r['first_ms'])
