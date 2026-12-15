from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import sqlite3
from s2r_jointloop import catalog as cat


class Catalog(unittest.TestCase):
    def test_missing(self):
        with sqlite3.connect(':memory:') as con:
            cat.put(con,'readings',[dict(t='1797070548480009599',v=''),dict(t='2',v='.5')])
            self.assertEqual(con.execute('select * from readings').fetchall(),[(1797070548480009599,None),(2,.5)])
            with self.assertRaises(ValueError):cat.put(con,'drop table;',[dict(x=2)])

    def test_trace_escape(self):
        with self.assertRaises(ValueError):cat.link(Path('/tmp'),'../oops','f')

    def test_unique(self):
        good=[dict(group='V',name='dog')]
        with self.assertRaises(ValueError):cat.index(good*2)
