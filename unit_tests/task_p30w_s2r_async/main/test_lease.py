import unittest
from s2r_async.lease import Fresh,MS


def pair(i,age=100,flags=(0,0),shift=0):
    stamp=(i*100-age)*MS+shift
    return (i,stamp,i*100*MS,0,flags,True)


class AsyncTest(unittest.TestCase):
    def setUp(self):
        self.g=Fresh()

    def at(self,t,**kw):
        return self.g.tick(t*MS,**kw)

    def chain(self):
        for i in range(11):
            out=self.at(20*i,full=[pair(i//5)] if i%5==0 else [])
        return out

    def test_not_one_snapshot(self):
        self.assertFalse(self.at(0,full=[pair(0)])['valid'])

    def test_three_distinct(self):
        self.assertTrue(self.chain()['valid'])

    def test_lifetime(self):
        self.chain()
        a=self.at(220)
        self.assertEqual((a['valid'],a['age'],a['serial'],a['new']),(True,120*MS,2,False))

    def test_expiry(self):
        self.chain()
        for t in range(220,341,20):out=self.at(t)
        self.assertEqual(out['fault'],'image_deadline')
        self.assertFalse(self.at(360,full=[pair(3)])['valid'])

    def test_exact(self):
        self.assertFalse(self.at(0,full=[pair(0,230)])['fault'])

    def test_over(self):
        self.assertEqual(self.at(0,full=[pair(0,230,shift=-1)])['fault'],'image_deadline')

    def test_future(self):
        self.assertTrue(self.at(0,full=[pair(1)])['fault'])

    def test_duplicate(self):
        self.at(0,full=[pair(0)])
        self.assertEqual(self.at(20,full=[pair(0)])['fault'],'sequence')

    def test_side_missing(self):
        self.assertTrue(self.at(0,full=[pair(0,flags=(0,))])['fault'])

    def test_link(self):
        self.assertTrue(self.at(0,full=[(*pair(0)[:-1],False)])['fault'])

    def test_early(self):
        self.chain()
        self.assertFalse(self.at(220,alerts=[(4,True)])['valid'])
        for t in (240,260,280):self.at(t)
        self.assertTrue(self.at(300,full=[pair(3)])['alarm'])

    def test_repeated(self):
        self.chain()
        for t in range(220,401,20):
            v=self.at(t,full=[pair(t//100,flags=(int(t==300),0))] if t%100==0 else [])
        self.assertFalse(v['valid'])

    def test_gap(self):
        self.chain()
        self.assertEqual(self.at(240)['fault'],'tick_gap')

    def test_telemetry(self):
        self.chain()
        self.assertEqual(self.at(220,faults=['imu_rx'])['fault'],'imu_rx')
        self.assertFalse(self.at(240)['valid'])

    def test_age_uncertainty(self):
        row=pair(0,230)
        self.assertTrue(self.at(0,full=[(*row[:3],1,*row[4:])])['fault'])

    def test_unknown(self):
        self.assertTrue(self.at(0,full=[pair(0,flags=(0,2))])['unknown'])

    def test_independent(self):
        self.chain()
        self.assertFalse(self.at(220,clear=False)['valid'])
