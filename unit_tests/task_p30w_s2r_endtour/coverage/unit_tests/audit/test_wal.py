import sqlite3, unittest
from pathlib import Path
from contextlib import closing
from tempfile import TemporaryDirectory
from audit import HERE, wal_snapshot

class Pages(unittest.TestCase):
    def example(self):
        with TemporaryDirectory(dir=HERE) as dirname:
            p=Path(dirname)/'synthetic'
            with closing(sqlite3.connect(p)) as conn:
                self.assertEqual(conn.execute('pragma journal_mode=wal').fetchone()[0],'wal')
                conn.execute('create table x(n INTEGER)')
                conn.execute('insert into x values(22)')
                conn.commit()
                return p.read_bytes(), Path(str(p)+'-wal').read_bytes()
    def test_synthetic(self):
        image,wal=self.example()
        snapshot,n=wal_snapshot(image,wal)
        self.assertGreater(n,0)
        with TemporaryDirectory(dir=HERE) as d:
            p=Path(d)/'restored'
            p.write_bytes(snapshot)
            with closing(sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True)) as conn:
                self.assertEqual(conn.execute('select n from x').fetchall(),[(22,)])
        snapshot2,n2=wal_snapshot(image,wal[:-1])
        self.assertLess(n2,n)
        self.assertNotEqual(snapshot,snapshot2)
    def test_header(self):
        image,wal=self.example()
        with self.assertRaises(ValueError):
            wal_snapshot(image,wal[:24]+b'bad!'+wal[28:])
    def test_crc(self):
        image,wal=self.example()
        x=bytearray(wal)
        x[-5]^=17
        self.assertNotEqual(wal_snapshot(image,wal),wal_snapshot(image,x))
