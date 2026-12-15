"""Read the pre-existing V724 archive. Reject files that do not match this exact trial."""
from pathlib import Path
import json,os
import numpy as np
from s2r_interleave.repeat_sim import BASE,PINS,digest,rows,check

TESTS=BASE.parents[1]/'unit_tests'
HERE=TESTS/'task_p30w_s2r_split/rear'
OLD=TESTS/'task_p30w_s2r_isolation/main'
PARENT=OLD.parent/'SHA256SUMS'
ROOT=OLD/'实跑isolated/试验/pauseC/4/ok/V724/单穿'
OUTCOME=OLD/'评估isolated/执行.csv'
CROSS=OLD/'评估isolated/横穿.csv'
PRECEDENT=TESTS/'task_p30w_s2r_interleave/repeat/正式/量化.csv'
PIN={
 PARENT:'ef13c9a7807aefbbbe19ed12a47eaaa03c7c245455b91da648f7fd8f65bd33ad',
 OUTCOME:'4b010cd858a36ab79c9daaa05648364ca2cb2eb79892a82b48f8957f59cca37f',
 CROSS:'6effa04511be593b0bf313317673b47c363744c43d3b46788522f88a5b545948',
 PRECEDENT:'bf2c1f71cec7226a60081f840666e5840e0118f0d1b3716242c786502fd0d128',
 BASE/'s2r_interleave/repeat.py':'3456988e69c0aa1321848774b06f8c510e104b8e904fd5ebd3e33839c2fca0e2',
 BASE/'s2r_interleave/repeat_sim.py':'349e1c64bc5b207d4961964a21072fe77acd819d0d5a9aae530d2031d12db38e',
 BASE/'s2r_split/rear.py':'31faae5731a123847564acdf6e876f110e7eb7598020c2537c7becac64b36e8e',
 BASE/'s2r_jointloop/sight.py':'2678185d1d26ddf86bcc17fc22b9b685da618b1a9b89ce91cecea79ea9c3c0bb',
 BASE/'s2r_visibility/edges.py':'8bb4dc9dfb88eb42bbe899df37daf82dd8ae22552b1a196bd9b55152f7cf60b8',
 BASE/'s2r_blind/observe.py':'36e4c27b1e1867ea30da2f945ee4c936c006bcb54e20645da0d390a907ac31a2',
 **{BASE/k:v for k,v in PINS.items()}}
EXACT={
 'camera.npz':'4bdee4ce10e15926f291ac844ee2cff0d9e145b338223f50c7d31a05631d4867',
 'unified.npz':'e7282d3777bfe1d2b677d7b779b1c57563817d0ba02f451285a6e46cc25a799e',
 'V724-rgb.npz':'13203dc2c43d48e48e3f6440e8561c33c279f70c98f201783663d21536d6100a',
 'trace.npz':'deadae473c0575d4b0bc482e9688062836c3d94861720b43312ee40b8384a71d',
 'review.json':'670d7732d017ae7999194a44ac38ae69fcc26675e4de014bc34a33c7d75e8268',
 '设计.json':'a771ad2907de1012e05c1d3f2f95f9041c34fd9f20d25854c62069f83d486b4a'}

def archives():
    check(os.sched_getaffinity(0)<=set([28,29]),'CPU 28 and 29 only')
    files={}
    for name in EXACT:
        path,=ROOT.rglob(name)
        files[name]=path
    hashes={**PIN,**{path:EXACT[name] for name,path in files.items()}}
    for path,h in hashes.items():
        check(path.resolve()==path and digest(path)==h,path)
    outcome,=[r for r in rows(OUTCOME) if r['site']=='V724']
    crossing,=[r for r in rows(CROSS) if r['site']=='V724']
    check(all(outcome[k]==EXACT[src] for k,src in [('rgb_sha','V724-rgb.npz'),('clock_sha','camera.npz'),
         ('trace','trace.npz'),('monitor','unified.npz')]),'manifest')
    design=json.loads(files['设计.json'].read_text())
    batch,_,name=design['jobs'][0][:3]
    config=design['cases'][batch]['cfg']
    task=json.loads(files['review.json'].read_text())
    check(task['mode']=='clean' and task['fault']==outcome['reason']=='camera_stuck','original tag')
    with np.load(files['camera.npz'],allow_pickle=False) as z:ex=z['exposure'];pairs=z['pairs']
    with np.load(files['V724-rgb.npz'],allow_pickle=False) as z:rgb=z['rgb'];clock=z['clock']
    with np.load(files['trace.npz'],allow_pickle=False) as z:
        commands=z['command'];requests=z['requested'];obs=z['observations']
    with np.load(files['unified.npz'],allow_pickle=False) as z:records=z['received']
    n=len(records)
    check(n==358 and len(ex)==718 and len(pairs)==359 and
         np.array_equal(records[:,1],pairs[:n,0]-1) and np.array_equal(
         ex[:,0],np.repeat(pairs[:,0],2)) and np.array_equal(ex[:,3],pairs[:,1:3].flatten())
         and np.array_equal(ex[:,[1,2,4,5]],clock) and np.all(np.diff(records[:,:3],axis=0)>0)
         and np.all(np.diff(pairs[:,0])==1) and np.all(np.diff(pairs[:,1:3],axis=0)>0)
         and np.array_equal(records[:,2],clock[:2*n:2,0]) and np.all(records[:,10]==(records[:,0]>3000)),
         'sequence and timing')
    ok=[dict(file=str(f.relative_to(BASE.parents[1])),sha256=h) for f,h in hashes.items()]
    return (records,ex,pairs,rgb,config['maps']['V724'],config['conditions'][name]['V724'],
         commands,requests,obs,outcome,crossing,ok)
