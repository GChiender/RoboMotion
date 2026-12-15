"""Offline public CLI isolation checks."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from test_screen import packet
import run


class Intake(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.decoded=self.root/'decoded'
        self.decoded.mkdir()
        self.out=self.root/'summary'
        self.args=['exercise','--decoded',str(self.decoded),'--out',str(self.out)]
        w,_=packet()
        np.savez(self.decoded/'native.npz',**w)
        self.meta=dict(source_kind='synthetic', intervals_known=True, intervals=[],device='P30W-C0-HW0D3',
                       capture_id='a'*32,session=str(self.root),sha256={},closed_segments=1,
                       urdf_sha256='9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6',
                       native_sha256=hashlib.sha256((self.decoded/'native.npz').read_bytes()).hexdigest())
        self.save()

    def save(self):
        (self.decoded/'source.json').write_text(json.dumps(self.meta))

    def test_replay_error_preserved(self):
        with patch.object(run,'score_group',side_effect=ValueError('no history')):
            self.assertEqual(run.main(self.args), 2)
        r=json.loads((self.out/'groups.json').read_text())
        self.assertEqual(r['eligible'],1)
        self.assertEqual(r['scored'],0)
        self.assertIn('no history',r['groups'][0]['replay_error'])
        self.assertFalse(r['independent_validation'])
        self.assertFalse(r['physical_transfer'])
        self.assertFalse(r['real_quota'])
        for table in ['逐轴时延','分阶段误差','动作筛查','断流']:
            self.assertTrue((self.out/(table+'.csv')).exists())

    def test_no_overwrite(self):
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            run.main(self.args)

    def test_wrong_role_digest_or_urdf(self):
        for k in ['source_kind','native_sha256','urdf_sha256','device']:
            old=self.meta[k]
            self.meta[k]='real'
            self.save()
            with self.assertRaises(ValueError):
                run.main(self.args)
            self.meta[k]=old
        self.save()
        with self.assertRaises(ValueError):
            run.main(['historical',*self.args[1:]])

    def test_calibration_rejects_cache_without_decode(self):
        with patch.object(run,'decode') as decode:
            with self.assertRaises(SystemExit):
                run.main(['calibration',*self.args[1:]])
            decode.assert_not_called()

    def test_refuse_before_decode_and_recheck(self):
        args=['calibration','--calibration','early','manifest1','h1',
              '--blind','late','manifest2','h2','--out',str(self.out)]
        with patch.object(run,'verify_pair',side_effect=ValueError),patch.object(run,'decode') as decode:
            with self.assertRaises(ValueError):
                run.main(args)
            decode.assert_not_called()
        before=dict(session='/calib',capture_id='a'*32,sha256={})
        with patch.object(run,'verify_pair',side_effect=[before,{}]),patch.object(run,'decode') as decode:
            with self.assertRaises(ValueError):
                run.main(args)
            self.assertEqual(decode.call_count,1)
            self.assertEqual(str(decode.call_args.args[0]),'/calib')

    def test_protect_other_capture_folders_and_input(self):
        captures=self.root/'archive'
        for parent in [captures/'a-sealed-session',self.decoded]:
            with patch.object(run,'CAPTURES',captures),patch.object(run,'score_group',side_effect=ValueError):
                with self.assertRaises(ValueError):
                    run.main(self.args[:-1]+[str(parent/'new')])
                self.assertFalse((parent/'new').exists())

    def test_reject_changed_metadata_while_scoring(self):
        def changed(*args):
            self.meta['capture_id']='b'*32
            self.save()
            raise ValueError('changed source')
        with patch.object(run,'score_group',side_effect=changed):
            with self.assertRaises(ValueError):
                run.main(self.args)
        self.assertFalse((self.out/'groups.json').exists())
