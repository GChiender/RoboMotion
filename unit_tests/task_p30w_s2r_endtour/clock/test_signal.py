import csv,unittest
from s2r_endtour.clock_core import OLD,WARM,SIDES,digest
from s2r_endtour.clock_signal import audit_order,alarms,changes,view_diff

class Signal(unittest.TestCase):
    def setUp(self):
        with (OLD/'整场.csv').open(encoding='utf-8-sig') as f:
            it=csv.DictReader(f)
            self.items=[next(it) for _ in range(WARM+1)]
        self.plan=[dict(jpeg=int(x['seq']),due=int(x['due_ns']),front=int(x['front_due_ns']),rear=int(x['rear_due_ns'])) for x in self.items]

    def test_legacy_order(self):
        self.assertEqual(len(audit_order(self.items,self.plan,1)),9)
        with self.assertRaises(ValueError):audit_order(self.items[:-1],self.plan,1)
        x=self.items[-1]
        for k,v in dict(order='5',origin='0',slot='2',index='1',parallel='0',first2_alarm='2',
                copied_ns=x['finish_ns'],front_due_ns=x['rear_due_ns'],released_ns=x['finish_ns'],
                warm='1',affinity='0',seq='1234',latency_ns='0',detail0='a').items():
            with self.subTest(field=k), self.assertRaises(ValueError):
                audit_order(self.items[:-1]+[dict(x,**{k:v})],self.plan,1)

    def test_first_actual(self):
        t=dict(due=13,initial0=79,initial2=82)
        self.assertEqual([alarms(dict(first0_alarm=a,first2_alarm=b),t) for a,b in [('0','0'),('1','1'),('1','0'),('0','1')]],
                         [None,66,66,69])

    def test_changes(self):
        x=self.items[-1]
        self.assertEqual(changes(x,None),(None,None,None))
        self.assertEqual(changes(x,x),(0,0,0))
        self.assertEqual(changes(x,dict(x,detail0='bad',terminal2='bad',full2_alarm='?',crops='n')),(2,1,1))

    def test_side_history(self):
        views=[dict(ego_valid=True,camera='video'+s,first=dict(alarm=j>0),full=dict(alarm=j==0)) for j,s in enumerate(SIDES)]
        x={k:val for j,s in enumerate(SIDES) for k,val in [('terminal'+s,digest(views[j])),('first'+s+'_alarm',str(j)),('full'+s+'_alarm',str(1-j))]}
        self.assertEqual(view_diff(x,views,False),(0,0))
        self.assertEqual(view_diff(x,views,True),(2,0))
        self.assertEqual(view_diff(x,views[::-1],False),(2,4))
