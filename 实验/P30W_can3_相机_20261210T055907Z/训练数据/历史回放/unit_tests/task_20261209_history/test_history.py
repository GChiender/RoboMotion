import hashlib,json,re,subprocess,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

ARCHIVE=Path('../../历史记录/j000.tar.zst')
MEMBER='joint/joint_state_20261209_204655.log'
SAMPLE=Path('j000_204655.npz')
PYTHON='/usr/bin/python3'
FIELDS={'position':'q','velocity':'dq','effort':'tau','motor_temp':'motor_temp','pcb_temp':'pcb_temp','state_num':'state_num','err_num':'err_num','heart':'heart'}


def member_bytes():
    return subprocess.check_output(['tar','--use-compress-program=zstd','--occurrence=1','-xOf',str(ARCHIVE),'--',MEMBER])


class Playback(unittest.TestCase):
    def test_H1_count_and_ends(self):
        data=member_bytes()
        lines=data.splitlines()
        self.assertEqual(len(lines)-1,6716)
        self.assertTrue(SAMPLE.exists(),'missing historical NPZ with 6716 records')
        with np.load(SAMPLE,allow_pickle=False) as d:
            self.assertEqual(d['source_sha256'].item(),hashlib.sha256(data).hexdigest())
            self.assertEqual(d['q'].shape,(6716,16))
            for key in ['send_ns','record_ns']:
                self.assertEqual(d[key].shape,(6716,))
                self.assertEqual(d[key].dtype,np.int64)
            for i,line in [(0,lines[1]),(-1,lines[-1])]:
                cols={k:json.loads(v) for k,v in re.findall(r'([.\w]+)=(\S+)',line.decode())}
                self.assertEqual(d['send_ns'][i],cols['data.send_time_ns'])
                self.assertEqual(d['record_ns'][i],cols['record_time_ns'])
                names=cols['data.joint_name']
                self.assertEqual(d['joint_names'].tolist(),names)
                for k,v in FIELDS.items():
                    self.assertEqual(d[v].shape,(6716,16))
                    self.assertEqual(d[v][i].tolist(),cols['data.'+k])

    def test_H2_single_plain_log(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            src=Path(tmp)/'joint_state.log'
            dst=Path(tmp)/'single.npz'
            src.write_bytes(member_bytes())
            before=hashlib.sha256(src.read_bytes()).hexdigest()
            subprocess.run([PYTHON,'-B','history.py',str(src),str(dst)],check=True)
            self.assertEqual(before,hashlib.sha256(src.read_bytes()).hexdigest())
            with np.load(SAMPLE,allow_pickle=False) as a, np.load(dst,allow_pickle=False) as b:
                self.assertEqual(a.files,b.files)
                for k in a.files:
                    np.testing.assert_array_equal(a[k],b[k])

    def test_H3_order_and_damage(self):
        from history import convert
        prefix,row=member_bytes().splitlines()[:2]
        expected=convert(prefix+b'\n'+row)
        def reverse(m):
            return json.dumps(json.loads(m[0])[::-1],separators=(',',':')).encode()
        shuffled=convert(prefix+b'\n'+re.sub(rb'\[[^]]+\]',reverse,row))
        for k in ['joint_names',*FIELDS.values()]:
            np.testing.assert_array_equal(expected[k],shuffled[k])
        for broken in [b'',prefix,prefix+b'\n'+row.replace(b'FL_hip_joint',b'RL_hip_joint'),prefix+b'\n'+row[:-3]]:
            with self.assertRaises(ValueError):
                convert(broken)
