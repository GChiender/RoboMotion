import unittest
from s2r_earlystop.inspection import Reader,panel

class Frame(unittest.TestCase):
    def test_duplicate(self):
        x=panel.make('normal',9140104,held=True)
        r=Reader(True)
        self.assertEqual(r.vote(x),'normal')
        self.assertEqual(r.vote(x.copy()),'unknown')
        self.assertEqual(Reader(True).vote(x),'normal')
    def test_repeat_alarm(self):
        x=panel.make('alarm',9140104,held=True)
        r=Reader(True)
        self.assertEqual([r.vote(x),r.vote(x)],['alarm','alarm'])
    def test_fake(self):
        x=panel.make('alarm',9140104,'decoy',held=True)
        self.assertEqual(Reader(False).vote(x),'normal')
        self.assertEqual(Reader(True).vote(x),'unknown')
