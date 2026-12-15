from s2r_endtour import timing,source
from s2r_continuum import endurance
from unittest import TestCase
class Continuation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table=[tuple(int(r[k]) for k in endurance.CLOCK) for r in endurance.read(source.BASE/'延长/逐对.csv')]
    def test_old_not_twenty(self):
        for arm in ['cut','full']:
            with self.assertRaises(ValueError):timing.bind(self.table,self.table,arm)
    def test_old_order(self):
        data=self.table
        self.assertEqual(timing.bind(data,data,'legacy'),data)
        for rows in (data[::-1],data[:-1],data+[data[-1]],data[:600]+data[599:]):
            with self.assertRaises(ValueError):timing.bind(rows,data,'legacy')
    def test_cut_respects_late_frame(self):
        a=source.stream()[0]
        full=[(i,f,r,q,rx+90_000_000,d) for i,f,r,q,d,rx,*rest in a]
        cut=timing.bind(full,full,'cut')
        self.assertEqual(len(cut),13456)
        self.assertEqual(cut[-1][2],900056495000)
        self.assertEqual(timing.bind(full,full,'full')[-1][2],1200012617000)
        edited=full.copy()
        edited[-2]=(*full[-2][:4],full[-2][4]+1,full[-2][5])
        with self.assertRaises(ValueError):timing.bind(edited,full,'cut')
