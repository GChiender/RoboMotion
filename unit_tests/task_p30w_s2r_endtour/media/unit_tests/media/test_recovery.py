import unittest
from hashlib import sha256
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import cv2, numpy as np,json
import media

class Readback(unittest.TestCase):
    def test_mutation(self):
        with TemporaryDirectory(dir=media.WORK) as d:
            f=Path(d)/'synth'
            f.write_bytes(b'abc')
            h=sha256(b'abc').hexdigest()
            self.assertEqual(media.read_checked(f,h),b'abc')
            f.write_bytes(b'abd')
            with self.assertRaises(ValueError):media.read_checked(f,h)
            sym=Path(d)/'link'
            sym.symlink_to(f)
            with self.assertRaises(ValueError):media.read_checked(sym)
    def test_trailing(self):
        _,encoded=cv2.imencode('.jpg',np.zeros((64,64),dtype=np.uint8))
        arr=encoded.tobytes()
        t=dict(offset_bytes=0,length_bytes=len(arr),jpeg_markers=True)
        rows=[t,t,dict(offset_bytes=len(arr),length_bytes=0,jpeg_markers=False)]
        sidecar=b'\n'.join(json.dumps(x).encode() for x in rows)
        with patch.object(media,'read_object',side_effect=[arr+b'remain',sidecar]):
            result=media.inspect((('C','video0',1),{'mjpg':0,'jsonl':1}))
        self.assertEqual((result['ok'],result['offset_error'],result['empty'],result['tail_bytes']),(2,1,1,6))
