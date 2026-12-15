import unittest
from s2r_unified.pipe import latest


class Queue(unittest.TestCase):
    def test_successor_blocks_gpu(self):
        # Each job is ((dispatch0, dispatch1), (decode0, decode1), joint work).
        a=((2,1),(2,3),8)
        b=((1,1),(1,1),9)
        # The second job must start joint work by time 16, not 20.
        self.assertEqual(latest([20,25],[a,b]), [(4,4),(14,14)])

    def test_successor_blocks_one_decoder(self):
        a=((2,1),(2,3),2)
        b=((1,1),(15,1),2)
        self.assertEqual(latest([20,25],[a,b]), [(4,14),(7,21)])

    def test_earliest_due_finds_boundary(self):
        from s2r_unified.pipe import completed
        jobs=[((2,1),(2,3),2),((1,1),(15,1),2)]
        self.assertEqual(completed([(4,4),(7,7)],jobs),[10,25])
        self.assertEqual(completed([(5,5),(7,7)],jobs),[11,26])

    def test_negative_lag(self):
        with self.assertRaises(ValueError):
            latest([100],[((0,-1),(0,1),0)])

    def test_lost_lane(self):
        with self.assertRaises(ValueError):
            latest([100],[((0,1),(1,),2)])
    
    def test_coverage(self):
        with self.assertRaises(ValueError):
            latest([3],[])

    def test_native_decode_and_joint_queue(self):
        from s2r_unified.pipe import completed,jobs_from
        rows=[dict(due=[0,3],arr=[1,4],begin=[2,4],end=[8,5],infer=9,done=17),
              dict(due=[6,5],arr=[7,6],begin=[8,7],end=[10,12],infer=18,done=20)]
        self.assertEqual(completed([r['due'] for r in rows],jobs_from(rows)),[17,20])
        self.assertEqual(jobs_from(rows)[1],((1,1),(2,6),3))

    def test_rate_requires_positive_integer(self):
        from s2r_unified.pipe import jobs_from
        for n in (-1,0,2.3,True):
            with self.assertRaises(ValueError):
                jobs_from([],n)

    def test_reverse_boundary_bruteforce(self):
        from s2r_unified.pipe import completed
        import random
        rng=random.Random(20261213)
        for n in range(1,25):
            jobs=[((rng.randrange(3),rng.randrange(3)),(rng.randrange(15),rng.randrange(15)),rng.randrange(1,20)) for _ in range(n)]
            deadlines=[1000+10*i for i in range(n)]
            caps=latest(deadlines,jobs)
            arrivals=[(c,c) for c in map(min,caps)]
            def fits(inputs):
                return all(a<=b for a,b in zip(completed(inputs,jobs),deadlines))
            self.assertTrue(fits(arrivals))
            for j,(a,b) in enumerate(caps):
                for lane in [(a+1,0),(0,b+1)]:
                    trial=[(0,0)]*n
                    trial[j]=lane
                    self.assertFalse(fits(trial))


class Gate(unittest.TestCase):
    def test_skip_latches(self):
        from s2r_async.lease import Fresh,MS
        g=Fresh()
        g.tick(100*MS,[(5,0,100*MS,0,(0,0),True)])
        self.assertEqual(g.tick(120*MS,[(7,20*MS,120*MS,0,(0,0),True)])['fault'],'sequence')
        for i in range(1,5):
            self.assertFalse(g.tick((120+20*i)*MS,[(7+i,(20+20*i)*MS,(120+20*i)*MS,0,(0,0),True)])['valid'])

    def test_expired_alarms_stay_visible(self):
        from s2r_async.lease import Fresh,MS
        v=Fresh().tick(250*MS,[(5,0,250*MS,1,(1,0),True)])
        self.assertEqual((v['valid'],v['alarm'],v['fault']),(False,True,'expired'))

    def test_exact_expiry_and_reserve(self):
        from s2r_async.lease import Fresh,MS,TTL,STEP
        self.assertEqual((TTL,STEP),(250*MS,20*MS))
        for delta,expect in ((0,None),(1,'image_deadline')):
            v=Fresh().tick(TTL-STEP,[(5,0,TTL-STEP,delta,(0,0),True)])
            self.assertEqual(v['fault'],expect)


class Phase(unittest.TestCase):
    def test_joint_start_and_hint(self):
        from s2r_unified.pipe import project
        g=dict(due=[40,50],arr=[42,51],begin=[43,52],end=[52,53],infer=55,done=65)
        # A clearance cannot predate delivery of its last side, and each segment rounds up.
        self.assertEqual(project([g],[(10,10)],[[60]],2),[(18,[21],23)])
