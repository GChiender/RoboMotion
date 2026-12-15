import unittest
from s2r_unified import real


class Period(unittest.TestCase):
    def test_q_cycle(self):
        q = [70,85,95,70,85,95]
        self.assertEqual([real.period(q[:n]) for n in range(1,7)], [0,0,0,0,0,3])

    def test_constant(self):
        self.assertEqual(real.period('ABBBBBB'), 1)

    def test_alternating(self):
        self.assertEqual(real.period('ABABAB'), 2)

    def test_different_order(self):
        self.assertEqual(real.period('ABCACB'), 0)

    def test_four(self):
        self.assertEqual(real.period('ABCDABCD'), 0)

    def test_change(self):
        self.assertEqual(real.period('AAAAAB'), 0)

    def test_sides(self):
        self.assertEqual(trial(gap=100000000)[-1], (3, 0))

    def test_too_late(self):
        self.assertEqual(trial(gap=150000000)[-1], (0, 0))

    def test_last_good(self):
        self.assertEqual(trial(gap=149999999)[-1], (3, 0))

    def test_seq_jump(self):
        self.assertEqual(trial(skip=1)[-1], (0, 0))

    def test_timestamp_reversed(self):
        self.assertEqual(trial(gap=-1)[-1], (0, 0))

    def test_timestamp_duplicate(self):
        self.assertEqual(trial(gap=0)[-1], (0, 0))


def trial(gap=100000000, skip=0):
    periods=real.Content()
    return [periods.add(i+skip*int(i>=3), (i*100000000,i*100000000+(gap-100000000)*int(i>=3)), (i%3,i))
            for i in range(6)]


class Split(unittest.TestCase):
    def test_skip_old_and_gap(self):
        from s2r_unified.real import extras
        seq = ['quiet']*63
        usable = [True]*63
        usable[24] = False
        self.assertEqual(extras([0], seq, usable), [(24, 'quiet')])

    def test_no_overlap(self):
        with self.assertRaises(ValueError):
            real.extras([1,21], ['quiet']*64, [True]*64)

    def test_mixed(self):
        self.assertEqual(real.extras([], ['quiet']*19+['turn']*2, [True]*21), [(0, 'mixed')])

    def test_unknown(self):
        self.assertEqual(real.extras([], ['quiet']*20+['unknown'], [True]*21), [])

    def test_missing_side(self):
        with self.assertRaises(ValueError):
            real.Content().add(0, (1,), (1,))


class Replay(unittest.TestCase):
    def test_recorded_small_stream_size(self):
        import numpy as np
        from s2r_unified.real_lanes import code,cv2
        from types import SimpleNamespace
        jpeg=cv2.imencode('.jpg',np.zeros((480,640,3),np.uint8))[1].tobytes()
        self.assertEqual(len(code(SimpleNamespace(data=lambda:jpeg))),64)

    def test_reacquisition(self):
        from types import SimpleNamespace
        from s2r_unified.real_lanes import summarize
        rows=[SimpleNamespace(seq=i+int(i>=5),mono=i*100_000_000) for i in range(11)]
        head,data=summarize(rows,['x']*11)
        self.assertEqual(head,{'n':11,'windows':1,'hits':1})
        self.assertEqual([x['period'] for x in data],[0]*10+[1])

    def test_latest_frame_gap(self):
        import numpy as np
        from s2r_unified.real_run import evaluate
        from types import SimpleNamespace
        pairs=[(SimpleNamespace(seq=i,mono=i*100_000_000+60_000_000*int(i>=5)),)*2 for i in range(11)]
        data=[(np.zeros((54,96,3),np.uint8),)*2]*11
        pred,count=evaluate(pairs,data)
        self.assertEqual(pred[:,1,3].tolist(), [False]*10+[True])
        self.assertEqual(count.tolist(), [1,2,3,4,5,1,2,3,4,5,6])
