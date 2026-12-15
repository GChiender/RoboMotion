import csv,unittest
from s2r_endtour.clock_core import OLD,MS
from s2r_endtour.clock_signal import audit_order
from s2r_endtour.clock_tail import segments,rebuild,controls,context

class Tail(unittest.TestCase):
    def setUp(self):
        with (OLD/'整场.csv').open(encoding='utf-8-sig') as f:
            it=csv.DictReader(f)
            x=[next(it) for _ in range(15)]
        p=[dict(jpeg=int(r['seq']),due=int(r['due_ns']),rear=int(r['rear_due_ns']),front=int(r['front_due_ns'])) for r in x]
        self.t=audit_order(x,p,1)
        self.s=[int(r['slot']) for r in x]

    def test_exact(self):
        i=12
        c=context(self.s)
        t=self.t[i]
        stage=segments(t,self.t[i-1],self.t[c[i]])
        self.assertTrue(stage and min(stage.values())>=0)
        sim=rebuild(t,self.t[i-1],self.t[c[i]],stage)
        for k in ['begin','decoded','resume','native','copied','released','initial0','initial2','feature','post','finish']:
            self.assertEqual(sim[k],t[k])

    def test_predecessor_blocks_release(self):
        t,prev,slot=self.t[-1],self.t[-2],self.t[-3]
        stage=segments(t,prev,slot)
        prev2=dict(prev,feature=t['decoded']+12*MS)
        sim=rebuild(t,prev2,slot,stage)
        self.assertEqual(sim['resume'],prev2['feature']+stage['gpu_release'])
        self.assertGreaterEqual(sim['post'],prev2['finish'])

    def test_overlap(self):
        t,prev,slot=self.t[-1],self.t[-2],self.t[-3]
        stage=segments(t,prev,slot)
        sim=rebuild(t,prev,slot,dict(stage,regions=stage['regions']+50*MS))
        self.assertEqual(sim['initial2'],t['initial2'])
        self.assertEqual(sim['feature'],t['regions']+50*MS+stage['join'])
        self.assertLessEqual(sim['finish'],t['finish']+50*MS)

    def test_control(self):
        t=[dict(measure_seq=j,crops=c) for j,c in [(5,2),(8,2),(5,1),(5,2),(5,2)]]
        self.assertEqual(controls(t),[[3,4],[],[],[0,4],[0,3]])
        self.assertEqual(context([0,0,1,1,0,1]),[None,0,None,2,1,3])
