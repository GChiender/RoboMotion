import unittest
from s2r_crossing import view


class Cases(unittest.TestCase):
    def test_preserve_last_interval(self):
        self.assertEqual(view.runs([1,1,0,1,0,1]),[[0,40],[60,80],[100,120]])

    def test_all_quiet_and_bad_signal(self):
        self.assertEqual(view.runs([0,0]),[])
        self.assertEqual(view.runs([1]),[[0,20]])
        for m in ([],[1,2],[1,float('nan')],[[1,1]]):
            with self.assertRaises(ValueError):view.runs(m)

    def test_held_graph_states(self):
        ev=[dict(ms=0,upstream=True,permit=False),dict(ms=60,upstream=False,permit=False)]
        high,permitted=view.upstream(ev,4)
        self.assertEqual(high.tolist(),[True,True,True,False])
        self.assertFalse(permitted.any())
        for times in ([1,20],[0,0],[0,21],[0,60,40]):
            with self.assertRaisesRegex(ValueError,'clock'):
                view.upstream([dict(ms=t) for t in times],10)

    def test_only_standard_medium(self):
        jobs=[['standard','medium',s,k,'lookout'] for s in view.SITES for k in view.KINDS]
        self.assertEqual(len(view.order(jobs+[['standard','strip','U801','avoid_right','lookout']])),96)
        for invalid in (jobs[1:],jobs+[jobs[0]],jobs[:-1]+[jobs[0]]):
            with self.assertRaises(ValueError):view.order(invalid)

    def test_last_pose_after_decimation(self):
        import base64,numpy as np
        q=np.zeros((1023,7));q[:,3]=1;q[:,0]=np.arange(len(q))/1000
        q[-1,3]=q[-1,6]=2**-.5
        raw,n,heading=view.package(q)
        self.assertEqual(n,1004)
        self.assertAlmostEqual(heading,90.)
        points=np.frombuffer(base64.b64decode(raw),dtype='<i2').reshape(-1,3)
        self.assertEqual(points[1000:,0].tolist(),[1000,1010,1020,1022])
        self.assertEqual(points[-1,2],9000)
        q[50,0]=np.nan
        with self.assertRaises(ValueError):view.package(q)

    def test_inline_evidence_escaping(self):
        self.assertNotIn('</script><script>bad',view.render(dict(site='</script><script>bad')))
