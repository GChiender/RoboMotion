import unittest
from s2r_passage import view

class Page(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(view.KINDS),16)
        self.assertIn('direct_plusslowW',view.KINDS)
        self.assertIn('avoid_minusfast',view.KINDS)
        self.assertEqual(len(set(view.KINDS)),16)

    def fake(self):
        s={'jobs':[],'rejected':[],'closures':{}}
        for i,id in enumerate(view.SITES):
            blocked=i>=16
            s['closures'][id]=dict(legs=[] if blocked else [1])
            for k in view.KINDS:
                if blocked and k.startswith('avoid_'):s['rejected'].append(dict(site=id,kind=k,reason='no_route'))
                else:s['jobs'].append([id,k,'lookout'])
        return s

    def test_missing_case_is_never_rejection(self):
        s=self.fake()
        self.assertEqual(len(view.schedule(s)),400)
        s['jobs'].pop()
        self.assertRaises(ValueError,view.schedule,s)
        s=self.fake()
        s['rejected'][0]['reason']='empty'
        self.assertRaises(ValueError,view.schedule,s)
        s=self.fake()
        s['closures']['R501']['legs']=[]
        self.assertRaises(ValueError,view.schedule,s)

    def test_reject_duplicate(self):
        s=self.fake()
        s['jobs'][-1]=s['jobs'][1]
        self.assertRaises(ValueError,view.schedule,s)

    def test_frame_safety(self):
        text=view.html([dict(name='</script><script>!')])
        self.assertNotIn('<script>!',text)
        self.assertIn("connect-src 'none'",text)
        for k in ['http:', 'https:', 'file:', 'fetch(']:self.assertNotIn(k,text)

    def test_tick_alignment(self):
        r=dict(x='1.01',y='2.123',heading='-.4',person_x='',person_y='',speed='.2',
               graph='0',enabled='0',stopped='0',range_received='0',early_alarm='0',rgb='1',
               inside_ms='0',overlap_ms='0',graph_overlap_ms='0',t='0',peak='.01',spin='.05',cmd='0',in_shadow='0')
        self.assertEqual(view.series([r]),[[1010,2123,-4000,-32768,-32768,200,528]])
        self.assertRaises(ValueError,view.series,[r,r])
        self.assertRaises(ValueError,view.series,[dict(r,person_x='2.5')])
        self.assertRaises(ValueError,view.series,[dict(r,x='inf')])
        self.assertRaises(ValueError,view.series,[dict(r,heading='4')])

    def test_quiet_gate(self):
        u=dict(peak='.01',spin='.05',enabled='0',graph='0',cmd='0')
        self.assertTrue(view.quiet(u))
        for k,n in dict(peak='.010001',spin='.05001',enabled='1',graph='1',cmd='1e-7').items():
            self.assertFalse(view.quiet({**u,k:n}))

    def test_partial_tick(self):
        run=dict(entry_ms=520.5,episodes=1,overlap_ms=0,stable_margin_ms=0.5,deny_lead_ms=500.5,all_still=1)
        event=dict(start='520.5',end='600',still='1',overlap='0',event='1')
        ticks=[dict(peak='.008',spin='.04',enabled='0',graph='0',cmd='0') for _ in range(30)]
        self.assertEqual(view.entries(run,[event],ticks),[[520.5,600,1]])
        ticks[26]['graph']='1'
        self.assertRaises(ValueError,view.entries,run,[event],ticks)
        self.assertRaises(ValueError,view.entries,run,[],ticks)

    def test_no_intrusion(self):
        run=dict(entry_ms=None,episodes=0,overlap_ms=0,stable_margin_ms=None,deny_lead_ms=None,all_still=1)
        self.assertEqual(view.entries(run,[],[]),[])
        self.assertRaises(ValueError,view.entries,dict(run,stable_margin_ms=20),[],[])

    def test_verified_payload(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from hashlib import sha256
        with TemporaryDirectory() as folder:
            root=Path(folder);path=Path('a.npz')
            data=b'unittest data'
            (root/path).write_bytes(data)
            h=sha256(data).hexdigest()
            self.assertEqual(view.checked(root,path,h).read(),data)
            self.assertRaises(ValueError,view.checked,root,path,'0'*64)
            self.assertRaises(ValueError,view.checked,root,Path('../a.npz'),h)
            (root/'symlink').symlink_to(path)
            self.assertRaises(ValueError,view.checked,root,Path('symlink'),h)

    def test_pixel_codec(self):
        import numpy as np
        base=np.array(view.occlude.original((0,0,0),None,0,False))
        red=base.copy()
        red[3:9,5:11]=(214,48,30)
        masked=red.copy();masked[:,7:9]=base[:,7:9]
        self.assertEqual(view.encode(red,masked),[3,9,5,11,5,7,9,11])
        self.assertEqual(view.encode(red,base),[3,9,5,11])
        self.assertEqual(view.encode(base,base),[])
        masked[4,5]=0
        self.assertRaises(ValueError,view.encode,red,masked)
