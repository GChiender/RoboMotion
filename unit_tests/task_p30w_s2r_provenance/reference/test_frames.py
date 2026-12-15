import tempfile, unittest, json
from pathlib import Path
from s2r_provenance.reference_import import frames, digest, save

class Completeness(unittest.TestCase):
    def test_missing_trailing_shard(self):
        with tempfile.TemporaryDirectory() as root:
            session = Path(root)
            a = dict(epoch=1,sequence=0,board_unix_ns=10,offset_bytes=0,length_bytes=4,
                     boot_id='test',v4l2_mono_ns=3,clock_offset_ns=7,host_rx_mono_ns=20,clock_uncertainty_ns=0)
            (session/'session.json').write_text(json.dumps(dict(source_kind='real',device='P30W-C0-HW0D3')))
            rows=[]
            for c in ('video0','video2'):
                d=session/'同步影像'/c
                d.mkdir(parents=True)
                (d/'1.jsonl').write_text(json.dumps(a))
                rows.append(dict(a,camera=c,mjpg_file=c+'/1.mjpg',imu_board_ns='',status='missing',
                                 raw_file='',line_1based=''))
            (d/'2.jsonl').write_text(json.dumps(dict(a,sequence=1)))
            mf=session/'manifest'
            mf.write_text(''.join(f'{digest(p)}  ./{p.relative_to(session)}\n' for p in session.rglob('*.json*')))
            save(session/'index',rows)
            with self.assertRaisesRegex(ValueError,'incomplete metadata'):
                frames(session,mf,session/'index')
