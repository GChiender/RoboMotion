import hashlib,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from audit import classify

class Match(unittest.TestCase):
    def test_rename(self):
        h=hashlib.sha256(b'abc').hexdigest()
        with TemporaryDirectory(dir='.') as tmp:
            p=Path(tmp).resolve()/'new.bin';p.write_bytes(b'abc')
            self.assertEqual(classify(p,'new.bin',{3:{h:{'old.bin'}}}),('renamed',h))
    def test_same_size(self):
        h=hashlib.sha256(b'abc').hexdigest()
        with TemporaryDirectory(dir='.') as tmp:
            p=Path(tmp).resolve()/'new.bin';p.write_bytes(b'xyz')
            self.assertEqual(classify(p,'new.bin',{3:{h:{'new.bin'}}})[0],'no_content')
    def test_no_candidate(self):
        with TemporaryDirectory(dir='.') as tmp:
            p=Path(tmp).resolve()/'empty';p.touch()
            self.assertEqual(classify(p,'empty',{}),('no_length',''))
