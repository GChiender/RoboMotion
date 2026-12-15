from pathlib import Path
import sys,json,numpy as np
rows=[]
for b in Path(sys.argv[1]).glob('双向对照/45/normal/normal/bounded/DW/ramp/P*_sr9_hybrid_normal'):
 g=b/json.loads((b/'result.json').read_text())['name'];z=np.load(g/'trace.npz');r=json.loads((g/'review.json').read_text());ob=z['observations'];u=z['command'];v=z['requested']
 for item in r['geometry']:
    t=item['ms']//20
    if t>=len(ob): t-=1
    i=int(ob[t-1,1]);_,goal,h,inspect=r['tasks'][i]
    if 'RESUME' in next(e for e in r['events'] if e['ms']==item['ms'])['effects']:continue
    js=np.flatnonzero(np.any(u[:t],axis=1))
    if not len(js):continue
    j=js[-1]
    if t-j>250:continue
    e=np.rad2deg(np.angle(np.exp(1j*(h-ob[:,4]))));ang=np.rad2deg(h);side=((goal[1]-ob[j,3])*np.cos(h)-(goal[0]-ob[j,2])*np.sin(h))*1000
    rows.append((ang,side, e[j-7],e[j],e[t]-e[j],e[t],v[j-8,2],j*20,int(b.name[1:3])))
a=np.array(rows)
for k in range(-180,181,15):
 l=a[np.abs(a[:,0]-k)<7.5]
 if len(l):print(k,len(l),np.round(np.median(l[:,1:7],axis=0),2),np.round(np.quantile(l[:,4],[0,.25,.75,1]),2))
print(a[np.abs(a[:,5])>4.35].round(2))
