import unittest
import numpy as np
from s2r_camloop import boot as b

M=1_000_000


def stream(times,delta=0,ready=100):
    return np.array([[i,(100*i+delta)*M,(100*i+delta+ready)*M] for i in times],dtype=np.int64)


def gates(i,j,front=('D','a',1),rear=('D','a',1)):
    return b.select(i,j,front,rear)


class Match(unittest.TestCase):
    def test_same(self):
        ix,reason=gates(stream(range(6)),stream(range(6),-7))
        self.assertEqual(ix.tolist(),[[i,i] for i in range(1,6)])
        self.assertEqual(reason,{'start':1})

    def test_wrong_boot(self):
        with self.assertRaises(ValueError):
            gates(stream(range(4)),stream(range(4)),rear=('D','b',1))

    def test_camera_restart(self):
        with self.assertRaises(ValueError):
            gates(stream(range(4)),stream(range(4)),rear=('D','a',2))

    def test_session(self):
        with self.assertRaises(ValueError):
            gates(stream(range(4)),stream(range(4)),rear=('S','a',1))

    def test_missing(self):
        ix,rej=gates(stream(range(7)),stream([0,1,2,4,5,6]))
        self.assertEqual(ix.tolist(),[[1,1],[2,2],[5,4],[6,5]])
        self.assertEqual(rej,{'start':1,'front_only':1,'gap':1})

    def test_gap_both(self):
        ix,reason=gates(stream([0,1,4,5]),stream([0,1,4,5]))
        self.assertEqual(ix.tolist(),[[1,1],[3,3]])
        self.assertEqual(reason['gap'],1)

    def test_sequence_strict(self):
        with self.assertRaises(ValueError): gates(stream([0,1,1,2]),stream(range(4)))

    def test_capture_delta(self):
        a=stream(range(4))
        a[1,1:]+=60*M
        _,reason=gates(a,stream(range(4)))
        self.assertEqual(reason['gap'],2)

    def test_ambiguous(self):
        ix,reason=gates(stream(range(5)),stream(range(5),40))
        self.assertEqual(len(ix),0)
        self.assertEqual(reason['skew'],4)

    def test_nearest_required(self):
        a=stream(range(5))
        a[2,1:]-=45*M
        _,reason=gates(a,stream(range(5),33))
        self.assertEqual(reason['neighbor'],1)

    def test_late(self):
        ix,reason=gates(stream(range(5),ready=151),stream(range(5)))
        self.assertEqual(reason['late'],4)
        self.assertFalse(len(ix))


class Forecast(unittest.TestCase):
    def data(self,n):
        i=np.arange(n,dtype=np.int64)
        return i,i*(100*M),(i+1)*(100*M),np.linspace(0.,n-1,n)

    def test_first_available(self):
        out=b.forecast(*self.data(100))
        self.assertEqual(np.where(np.isfinite(out['boot']))[0][0],32)
        self.assertEqual(out['boot'][32],15)

    def test_strict_visibility(self):
        out=b.forecast(*self.data(100))
        self.assertEqual(out['median31'][48],31)

    def test_reset(self):
        seq,t,d,v=self.data(100)
        seq[50:]+=1
        out=b.forecast(seq,t,d,v)
        self.assertEqual(out['median31'][53],15)
        self.assertEqual(out['median31'][82],65)

    def test_calibration_split(self):
        seq,t,d,v=self.data(52)
        seq[7:]+=1
        out=b.forecast(seq,t,d,v)
        self.assertEqual(np.where(np.isfinite(out['boot']))[0][0],39)
        self.assertEqual(out['boot'][39],22)

    def test_no_current(self):
        seq,t,d,v=self.data(220)
        old=b.forecast(seq,t,d,v)
        v[129:]=np.arange(91)**3
        latest=b.forecast(seq,t,d,v)
        for k in old:np.testing.assert_equal(old[k][:131],latest[k][:131])

    def test_recurrence(self):
        seq,t,d,v=self.data(220)
        out=b.forecast(seq,t,d,v%11)
        np.testing.assert_equal(out['periodic'][120:],v[120:]%11)

    def test_nan(self):
        seq,t,d,v=self.data(220)
        v[30]=np.nan
        with self.assertRaises(ValueError):b.forecast(seq,t,d,v)

    def test_early_end(self):
        out=b.forecast(*self.data(30))
        self.assertTrue(np.isnan(out['boot']).all())

    def test_tick(self):
        self.assertEqual(b.tick(np.array([-1,0,1,19*M,20*M,20*M+1])).tolist(),[0,0,1,1,1,2])

class Scalar(unittest.TestCase):
    def test_steady(self):
        t=np.arange(143,dtype=np.int64)*100*M
        from s2r_camloop.boot_check import prior_only
        p,k=prior_only(t,t+101*M,np.arange(143)%11,145,-5)
        self.assertEqual((p,k),(145%11,11))

    def test_prior_calibration(self):
        from s2r_camloop.boot_check import prior_only
        t=np.arange(30,dtype=np.int64)*100*M
        p,k=prior_only(t,t+50*M,t/1e6,30,-5)
        self.assertEqual((p,k),(-5,0))

    def test_reference_versus_vector(self):
        from s2r_camloop.boot_check import prior_only
        rng=np.random.default_rng(23)
        seq=np.arange(300,dtype=np.int64)
        t=seq*100*M
        d=t+rng.integers(70*M,140*M,len(t),dtype=np.int64)
        v=seq%10+(rng.random(len(seq))-.5)/5
        vector=b.forecast(seq,t,d,v)['periodic']
        for i in (33,66,95,96,101,120,179,210,299):
            before=d<t[i]
            value,_=prior_only(t[before],d[before],v[before],i,np.median(v[:31]))
            self.assertAlmostEqual(value,vector[i])

    def test_unreadable(self):
        from s2r_camloop.boot_check import prior_only
        t=np.arange(44,dtype=np.int64)*100*M
        with self.assertRaises(ValueError):prior_only(t,t+50*M,t/1e6,43,-5)

class Missing(unittest.TestCase):
    def test_double_gap(self):
        from s2r_camloop.boot_check import missing
        gaps=missing('example',stream([4,5,10,11]),stream([3,4,5,11]))
        self.assertEqual([(row['first'],row['last'],row['camera']) for row in gaps],[(6,9,'both'),(10,10,'rear')])

    def test_edge_has_no_missing(self):
        from s2r_camloop.boot_check import missing
        self.assertEqual(missing('example',stream([1,2]),stream([0,1,2])),[])
