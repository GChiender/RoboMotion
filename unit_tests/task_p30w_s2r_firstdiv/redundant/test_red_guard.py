import unittest
import numpy as np
from s2r_firstdiv.red_guard import View, combine, pack, unpack, Watch
from s2r_floorframe.mask_live import FRONT

def obs(t=0,lost=(),near=()):
    bad=np.zeros(360,bool); short=bad.copy()
    bad[list(lost)]=True
    short[list(near)]=True
    return View(t,bad,short)

class Redundant(unittest.TestCase):
    def test_single_blind(self):
        lost=obs(lost=np.nonzero(FRONT)[0])
        self.assertEqual(combine(lost,obs(),obs()),(0,False,False))
        self.assertEqual(combine(obs(),lost,obs()),(0,False,False))
        self.assertEqual(combine(lost,lost,obs()),(0,False,True))
        self.assertEqual(combine(obs(),obs(),lost),(0,False,True))

    def test_adjacent_wrap(self):
        a=obs(lost=[0],near=[359]); b=obs(lost=[359],near=[0])
        self.assertEqual(combine(a,b,obs()),(0,True,False))
        self.assertEqual(combine(a,b,obs(lost=[45])),(0,True,True))
        self.assertEqual(combine(a,obs(),obs(near=[0])),(0,False,False))
        self.assertEqual(combine(a,obs(),obs(near=[167,168])),(0,True,False))

    def test_invalid(self):
        for view in (obs(lost=[8],near=[8]),View(0,np.zeros(5,bool),np.zeros(5,bool)),
                     View(0,np.zeros(360),np.zeros(360,bool))):
            with self.assertRaises(ValueError):combine(view,obs(),obs())
        self.assertIsNone(combine(None,obs(),obs()))
        self.assertIsNone(combine(obs(),obs(),None))

    def test_stale_and_missing_latched_after_40(self):
        for channel in range(3):
            for stamp in (0,200,None):
                watch=Watch()
                seq=[obs(100)]*3
                seq[channel]=obs(stamp) if stamp is not None else None
                for t in range(0,281,20):
                    packet=combine(*(seq if t==100 else [obs(t)]*3)) if t%100==0 else None
                    result=watch.step(t,packet)
                    self.assertEqual(result,'' if t<140 else ('missing' if stamp is None else 'stale'))
                self.assertEqual(watch.stop,140)

    def test_blind_latched(self):
        for bad,reason in ((obs(lost=[0]),'uncertain'),(obs(near=[0,1]),'occupied')):
            watch=Watch()
            for t in range(0,181,20):
                packet=(combine(bad,bad,obs()) if not t else combine(*[obs(t)]*3)) if t%100==0 else None
                self.assertEqual(watch.step(t,packet),reason if t>=40 else '')
            self.assertEqual(watch.stop,40)
            with self.assertRaises(ValueError):watch.step(220)

    def test_pack(self):
        group=(obs(0,[4,22]),obs(100,[8],[4]),obs(100,(),[34]))
        self.assertEqual(combine(*group),(-1,False,False))
        self.assertEqual(combine(*unpack(*pack(group))),(-1,False,False))
        for left,right in zip(group,unpack(*pack(group))):
            self.assertEqual(left.ms,right.ms)
            np.testing.assert_array_equal(left.missing,right.missing)
            np.testing.assert_array_equal(left.short,right.short)
