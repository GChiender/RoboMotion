import unittest
from s2r_blind import board

class Board(unittest.TestCase):
    def sample(self):
        return dict(t='0',occupied='0',permit='1',hold='0',hidden='0',masked='1',gap_mm='',overlap_ms='0.5',
            bx='1.2',by='4.2',heading='0.21',wx='',wy='',request='0.01',command='0',speed='0.02')
    def test_clock(self):
        with self.assertRaises(ValueError):board.pack(self.sample(),1)
    def test_packed(self):
        self.assertEqual(board.pack(self.sample(),0),[120000,420000,21000,None,None,None,200,0,100,18,1])
    def test_missing_disk(self):
        with self.assertRaises(ValueError):board.pack(dict(self.sample(),wx='1'),0)
    def test_not_finite(self):
        with self.assertRaises(ValueError):board.pack(dict(self.sample(),speed='NaN'),0)
    def test_disallowed(self):
        with self.assertRaises(ValueError):board.pack(dict(self.sample(),permit='0'),0)
    def test_overlap_clock(self):
        with self.assertRaises(ValueError):board.pack(dict(self.sample(),overlap_ms='0.3'),0)
    def test_wrong_batch(self):
        with self.assertRaises(ValueError):
            board.key(dict(kind='jitter',site='N411',arm='sector',batch='巡检',home_x='1.2'))
    def test_unknown_site(self):
        with self.assertRaises(ValueError):
            board.key(dict(kind='early',site='N419',arm='sector',batch='巡检',home_x='1.2'))
    def test_bay(self):
        self.assertEqual(board.key(dict(kind='early',site='N411',arm='sector',batch='候位',home_x='1.0')),
                         ('N411','early',1,'候位','sector'))
    def test_paired(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import csv
        with TemporaryDirectory() as d:
            root=Path(d)/'核验'
            root.mkdir()
            item=dict(arm='sector',site='N415',kind='early',home_x='1.2',batch='巡检')
            task=dict(item,reason='complete',provider='hybrid',overlap_ms='.5',horizon_ms='20')
            stamp=dict(item,**self.sample())
            def write(name,rows):
                with (root/(name+'.csv')).open('w',encoding='utf-8-sig')as f:
                    w=csv.DictWriter(f,fieldnames=rows[0])
                    w.writeheader();w.writerows(rows)
            write('任务',[task])
            with self.assertRaisesRegex(ValueError,'unpaired'):board.collect(root.parent)
            write('任务',[task,task])
            with self.assertRaisesRegex(ValueError,'duplicate'):board.collect(root.parent)
            write('任务',[task,dict(task,arm='lookout')])
            write('时序',[stamp])
            with self.assertRaisesRegex(ValueError,'missing'):board.collect(root.parent)
            write('时序',[stamp,dict(stamp,arm='lookout')])
            self.assertEqual(len(board.collect(root.parent)),2)
            self.assertNotIn('https:',board.render(root.parent))
            write('时序',[stamp,dict(stamp,arm='lookout',overlap_ms='0')])
            with self.assertRaisesRegex(ValueError,'overlap'):board.collect(root.parent)
