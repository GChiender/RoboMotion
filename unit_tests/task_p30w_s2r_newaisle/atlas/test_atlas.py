"""Renderer contracts using synthetic positions, timestamps and inaccessible-arm cases."""
import base64,csv,hashlib,json,tempfile,sys,unittest
from pathlib import Path
import numpy as np
from s2r_newaisle import atlas
PIC=base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def fake(root):
    groups=['0','4','5.5']
    bank=dict(device=False,arms=groups,maps={},table=[])
    orders=[];runs=[];stops=[]
    for j,s in enumerate(('V701','V702')):
        label=['错口风道 · 回形边柜','对角泵组 · 低位立柱'][j]
        mode=['hybrid','gpt'][j]
        bank['maps'][s]=dict(id=s,size=[18.,11.2],label=label,start=[1.8,5.6],
               points=[[7.,4.],[11.,2.],[15.,10.]],boxes=[[4.,2.,6.,3.+j,2.]])
        bank['table'].append(dict(site=s,mode=mode,label=label))
        orders.append(dict(site=s,mode=mode,approved=1-j,rejected='4|5.5' if j else 'none'))
        for k,arm in enumerate(groups):
            folder=root/'试验'/arm/'ok'/s
            path=folder/'单穿'/'lookout'/'trace.npz'
            path.parent.mkdir(parents=True)
            missed=j*k
            n=700 if missed!=1 else 107
            z=np.zeros((n,45))
            x=np.arange(n)/700
            z[:,0]=1.8+10*np.sin(np.pi*x)+k*.05
            z[:,1]=5.6+3.6*np.sin(2*np.pi*x)
            np.savez(path,plant=z)
            rgb=path.parent/(s+'-rgb.npz')
            np.savez(rgb,rgb=np.array([0]))
            entry=dict(site=s,trace=sha(path),source=str(path.relative_to(folder)),rgb=sha(rgb),
                       complete=int(missed!=1),qualified=int(not missed),provider=mode,
                       unknown=int(missed==2),reason='halt' if missed==1 else 'complete',home_mm=2. if missed!=1 else '')
            table(folder/'核验'/'单穿.csv',[entry])
            runs.append(dict(entry,arm=arm,mode=mode,approvals={0:3,1:0,2:2}[missed]))
            if missed==1:continue
            for st in (1,2,3):
                photo=path.with_name(f'station{st}.png')
                photo.write_bytes(PIC)
                ok=not (missed==2 and st==3)
                stops.append(dict(site=s,arm=arm,station=st,approved=int(ok),photo=sha(photo),
                    at_ms=st*2220,receipt_mm=1.34 if ok else '',drift_mm=2.2 if ok else ''))
    (root/'新布局.json').write_text(json.dumps(bank,ensure_ascii=False))
    for name,rows in [('工单',orders),('执行',runs),('到站',stops)]:
        table(root/'巡检'/(name+'.csv'),rows)
    return orders,runs,stops

class Atlas(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.orders,self.runs,self.stops=fake(self.root)
    def reject(self,name,rows):
        table(self.root/'巡检'/(name+'.csv'),rows)
        with self.assertRaises(ValueError):atlas.render(self.root)
    def test_complete_and_partial(self):
        records=atlas.pack(self.root)
        self.assertEqual(len(records),2)
        a,b=records
        self.assertEqual([r['arm'] for r in a['runs']],['0','4','5.5'])
        self.assertEqual([len(r['photos']) for r in b['runs']],[3,0,3])
        self.assertEqual([r['count'] for r in b['runs']],[700,107,700])
        self.assertIsNone(b['runs'][1]['home'])
        self.assertFalse(b['runs'][2]['photos'][-1]['ok'])
        self.assertEqual([r['peak'] for r in b['runs']],[0,50,100])
        self.assertEqual(b['runs'][0]['photos'][1]['ms'],4440)
    def test_repeatable_html(self):
        a=atlas.render(self.root)
        self.assertIn('V701',a)
        self.assertIn('Content-Security-Policy',a)
        self.assertNotIn('@@PAYLOAD@@',a)
        self.assertEqual(a,atlas.render(self.root))
    def test_layered_review(self):
        self.orders[0].update(approved=0,rejected='4')
        table(self.root/'巡检/工单.csv',self.orders)
        self.assertEqual(atlas.pack(self.root)[0]['rejected'],['4'])
    def test_signature(self):
        self.orders[0]['base']='wrong'
        self.orders[1]['base']=self.runs[3]['trace']
        self.reject('工单',self.orders)
    def test_trajectory_swap(self):
        self.runs[0]['home_mm']=42
        self.reject('执行',self.runs)
    def test_sim_truth(self):
        for row in self.stops:
            row.update(truth_receipt_mm=53.298,truth_receipt_deg=-3.145,truth_reached=1)
        table(self.root/'巡检/到站.csv',self.stops)
        pic=atlas.pack(self.root)[0]['runs'][1]['photos'][0]
        self.assertEqual(pic.get('truth'),53.30)
        self.assertTrue(pic.get('reached'))
    def test_run_missing(self):self.reject('执行',self.runs[:-1])
    def test_duplicate(self):self.reject('到站',self.stops+self.stops[:1])
    def test_mismatched_ticket(self):
        self.orders[1]['approved']=1
        self.reject('工单',self.orders)
    def test_off_grid(self):
        self.stops[0]['at_ms']=2199
        self.reject('到站',self.stops)
    def test_state_change(self):
        p=next(self.root.rglob('trace.npz'))
        p.write_bytes(b'edited')
        with self.assertRaises(ValueError):atlas.pack(self.root)
    def test_image_changed(self):
        next(self.root.rglob('station1.png')).write_bytes(b'changed')
        with self.assertRaises(ValueError):atlas.pack(self.root)
    def test_rgb_changed(self):
        next(self.root.rglob('*-rgb.npz')).write_bytes(b'edited')
        with self.assertRaises(ValueError):atlas.pack(self.root)
    def test_no_nonfinite(self):
        self.runs[0]['home_mm']='nan'
        self.reject('执行',self.runs)
    def test_provenance(self):
        self.runs[1]['trace']=self.runs[0]['trace']
        self.reject('执行',self.runs)

if __name__=='__main__':
    root=Path(sys.argv[1]);fake(root)
    (root/'fixture.html').write_text(atlas.render(root))
