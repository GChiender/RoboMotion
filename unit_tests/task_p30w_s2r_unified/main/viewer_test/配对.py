"""Read only the already-saved seven-step re-encoding controls. Do not assign outcomes."""
from pathlib import Path
from s2r_unified.atlas import rear_pixels,digest
import numpy as np

root=Path(__file__).resolve().parents[1]
for i in range(701,733):
    site=f'V{i}'
    evidence=[]
    for profile in ('odd','seven'):
        folder=root/'试验'/profile/'4/ok'/site
        with np.load(folder/'单穿/unified.npz') as monitor:
            data=monitor['received']
        first=data[np.flatnonzero(data[:,2]>=7900)[0],0]
        rgb,=folder.rglob(site+'-rgb.npz')
        row=dict(site=site,profile=profile,rgb_sha=digest(rgb),first_rx=int(first))
        entry=rear_pixels(folder,row,data)
        evidence.append((entry['times'],entry['sha']))
    if evidence[0]!=evidence[1]:raise ValueError(site)
    print('MATCH',site,evidence[0][1],evidence[0][0])
