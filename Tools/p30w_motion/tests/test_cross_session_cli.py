"""Operator-level cross-recording separation and immutable cohort contracts."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ENTRY = HERE / "motion"


class Cohorts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def cli(self, *args):
        return subprocess.run([str(ENTRY), *map(str,args)], text=True, capture_output=True, timeout=60)

    def capture(self, name, first, sid=None, kind="synthetic", data=True):
        folder = self.root/name
        output = folder/"command_events"
        output.mkdir(parents=True)
        import gzip
        (folder/"raw").mkdir()
        record=json.dumps([first,first,"latentos/imu",name.encode().hex()]).encode()+b"\n"
        (folder/"raw/000001.jsonl.gz").write_bytes(gzip.compress(record))
        (folder/"capture.json").write_text(json.dumps(dict(state="completed",closed_segments=1)))
        fake_hash=hashlib.sha256(b"fixture").hexdigest()
        (folder/"session.json").write_text(json.dumps(dict(device="fixture-P30W", source_kind=kind,
            capture_id=sid or name, urdf_sha256=fake_hash, host_unix_ns=first)))
        events=[]
        if data:
            event=output/"events/000001"
            event.mkdir(parents=True)
            np.savez(event/"window.npz",send_ns=np.array([first,first+10],dtype=np.int64),
                     t0_ns=np.int64(first),t1_ns=np.int64(first+10))
            events.append(dict(id="000001",changes=[],start_mono_ns=0,end_mono_ns=11))
        (output/"events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
        (output/"summary.json").write_text(json.dumps(dict(status="complete" if events else "no_changes",
            session=str(folder),event_count=len(events),comparison_urdf_sha256=fake_hash)))
        return folder

    def modules(self):
        import importlib.util
        import sys
        sys.path.insert(0,str(HERE))
        self.addCleanup(sys.path.remove,str(HERE))
        self.assertIsNotNone(importlib.util.find_spec("calibration_sessions"),"missing split verification")
        import calibration_sessions
        return calibration_sessions

    def test_operator_entry_and_record_hook(self):
        self.assertIn("calibrate",self.cli("--help").stdout)
        self.assertIn("--profile",self.cli("record","--help").stdout)
        self.assertIn("--validate",self.cli("calibrate","--help").stdout)
        self.assertIn("--profile",self.cli("validate","--help").stdout)

    def test_disjoint_splits_and_overlap_and_copies(self):
        m=self.modules()
        a=m.inspect_session(self.capture("train",100))
        b=m.inspect_session(self.capture("holdout",200))
        m.check_split([a.info],[b.info])
        c=m.inspect_session(self.capture("overlap",109))
        with self.assertRaises(ValueError):m.check_split([a.info],[c.info])
        clone=self.root/"copied"
        shutil.copytree(self.root/"train",clone)
        with self.assertRaises(ValueError):m.check_split([a.info],[m.inspect_session(clone).info])
        with self.assertRaises(ValueError):m.check_split([a.info,a.info],[b.info])

    def test_no_events_and_sources_of_different_origin(self):
        m=self.modules()
        no=m.inspect_session(self.capture("empty",100,data=False))
        rows=list(no.windows())
        self.assertEqual(len(rows),1)
        self.assertIsNone(rows[0]["window"])
        x=m.inspect_session(self.capture("normal",200,kind="real"))
        with self.assertRaises(ValueError):m.check_split([no.info],[x.info])

    def test_first_capture_and_explicit_reuse_have_identical_reports(self):
        import csv
        import os
        # Full model check on this station; pure source validation still runs elsewhere.
        cfg=Path(os.environ.get("P30W_MOTION_CONFIG",Path.home()/".config/robodog-lab/p30w-motion.json"))
        sim=Path(os.environ.get("P30_SIM_PYTHON", Path.home()/"miniconda3/envs/p30-sim2sim/bin/python"))
        if not (cfg.is_file() and sim.is_file()):
            self.skipTest("station model configuration unavailable")
        urdf=Path(json.loads(cfg.read_text())["urdf"])
        h=hashlib.sha256(urdf.read_bytes()).hexdigest()
        def local(name, stamp, kind="real", data=False):
            source=self.capture(name, stamp, kind=kind, data=data)
            for ref,key in (("session.json","urdf_sha256"),("command_events/summary.json","comparison_urdf_sha256")):
                path=source/ref
                doc=json.loads(path.read_text())
                doc[key]=h
                path.write_text(json.dumps(doc))
            return source
        current=local("current",100)
        later=local("later",200)
        external=local("other-device",50,kind="external")
        result=self.root/"first"
        automatic=[str(sim),"-B",str(HERE/"cross_calibration.py"),"--urdf",str(urdf),"--prior-siblings",
                   "--holdout",str(current),"--out",str(result)]
        proc=subprocess.run(automatic,text=True,capture_output=True,timeout=60)
        self.assertEqual(proc.returncode,0,proc.stderr)
        profile=result/"profile.json"
        self.assertEqual(json.loads(profile.read_text())["training_sessions"],[])
        self.assertEqual(json.loads((result/"report.json").read_text())["status"],"no_holdout_data")
        with (result/"per_joint.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len({r["joint"] for r in rows}),16)
        self.assertTrue(all(not r["real_delay_median_ms"] for r in rows))
        freeze=self.root/"frozen"
        good=self.cli("validate","--session",current,"--profile",profile,"--out",freeze,"--urdf",urdf)
        self.assertEqual(good.returncode,0,good.stderr)
        for filename in ("profile.json","per_joint.csv","report.json"):
            self.assertEqual((result/filename).read_bytes(),(freeze/filename).read_bytes())
        protected=freeze/"report.json"
        original=protected.read_bytes()
        self.assertNotEqual(self.cli("validate","--session",later,"--profile",profile,"--out",freeze).returncode,0)
        self.assertEqual(original,protected.read_bytes())
        denied=self.root/"wrong"
        self.assertNotEqual(self.cli("validate","--session",external,"--profile",profile,"--out",denied).returncode,0)
        self.assertFalse(denied.exists())
        doc=json.loads(profile.read_text())
        doc["parameters"]["FL_foot_joint"]["delay_ms"]=15
        broken=self.root/"modified.json"
        broken.write_text(json.dumps(doc))
        self.assertNotEqual(self.cli("validate","--session",later,"--profile",broken,"--out",denied).returncode,0)
        self.assertFalse(denied.exists())

        prior=local("earlier_recording",60,data=True)
        another=self.root/"automatic-second"
        picked=subprocess.run(automatic[:-1]+[str(another)],text=True,capture_output=True,timeout=60)
        self.assertEqual(picked.returncode,0,picked.stderr)
        split=json.loads((another/"split.json").read_text())
        self.assertEqual([Path(row["capture_path"]) for row in split["training"]],[prior])
        self.assertEqual([Path(row["capture_path"]) for row in split["validation"]],[current])


if __name__=="__main__":
    unittest.main()
