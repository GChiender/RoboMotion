"""Replay the actual JPEG on each observation; this module has no device access."""
from pathlib import Path
from contextlib import suppress
import hashlib
import json
import math
import os
import selectors
import subprocess
import sys
import time
from . import ReplayCamera,wrap


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _Decoder:
    """Only the frame locator and encoded pixels reach the image estimator."""
    def __init__(self, bank_path, session, camera):
        import cv2
        import numpy as np
        from .appearance import ViewBank
        from .build import jpeg,decode
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)

        class Frozen(ViewBank):
            def __init__(self):
                with np.load(bank_path, allow_pickle=False) as saved:
                    self.descriptors = saved[camera+"_descriptors"]
                    self.labels = saved[camera+"_orientation_deg"]
        self.model = Frozen()
        self.decode, self.read = decode,jpeg
        self.session = Path(session)

    def __call__(self, frame):
        try:
            data = self.read(self.session,frame)
            if hashlib.sha256(data).hexdigest() != frame["jpeg_sha256"]:
                raise ValueError("JPEG differs from recording")
            image = self.decode(data)
        except (OSError, ValueError):
            return dict(valid=False,confidence=0.,estimate_deg=None,reason='unavailable_image')
        return self.model.recognize(image)


def _serve():
    decoder = _Decoder(*sys.argv[2:5])
    print('{"ready":true}',flush=True)
    for line in sys.stdin:
        print(json.dumps(decoder(json.loads(line)),allow_nan=False),flush=True)


class _Worker:
    """Single persistent local stdio helper when the simulation Python lacks cv2."""
    def __init__(self,bank_path,session,camera):
        package=Path(__file__).resolve().parents[1]
        code="import sys; sys.path.insert(0,sys.argv[1]); from s2r_vision.pixels import _serve; _serve()"
        args=["/usr/bin/python3","-I","-B","-u","-c",code,str(package),str(bank_path),str(session),camera]
        self.proc=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                  env={**os.environ,"OPENBLAS_NUM_THREADS":"1"})
        try:
            if self._read(8)!={"ready":True}:
                raise RuntimeError("cannot initialise camera")
        except BaseException:
            self.close()
            raise

    def _read(self, timeout):
        with selectors.DefaultSelector() as selector:
            selector.register(self.proc.stdout,selectors.EVENT_READ)
            if not selector.select(timeout):
                raise TimeoutError("pixel decoder timed out")
            line=self.proc.stdout.readline()
            if not line:
                raise EOFError
            return json.loads(line)

    def __call__(self,frame):
        try:
            self.proc.stdin.write((json.dumps(frame)+"\n").encode())
            self.proc.stdin.flush()
            return self._read(1)
        except (OSError,EOFError,ValueError):
            # Never consume a late response as a new observation.
            self.close()
            return dict(valid=False,confidence=0.,estimate_deg=None,reason="worker_unavailable")

    def close(self):
        with suppress(BrokenPipeError):
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=2)
        self.proc.stdout.close()


class PixelReplayCamera(ReplayCamera):
    """ReplayCamera API with each JPEG checked and scored on demand."""
    def __init__(self,out_dir,session_dir,camera="video2"):
        out_dir=Path(out_dir)
        info=json.loads((out_dir/"vision.json").read_text())
        bank=out_dir/"banks.npz"
        if (info['bank_sha256']!=_digest(bank)
                or info['observation_sha256']!=_digest(out_dir/"observations.jsonl")):
            raise ValueError("camera cache checksum failed")
        super().__init__(out_dir,camera)
        fields=("frame_id","camera","sequence","observed_board_ns",
                "path","offset","size","jpeg_sha256")
        for direction, rows in self._sweeps.items():
            self._sweeps[direction]=[(a,{k:r[k] for k in fields}) for a,r in rows]
        args=bank,Path(session_dir).resolve(),camera
        try:
            self._decoder=_Decoder(*args)
        except ImportError:
            self._decoder=_Worker(*args)
        self.backend="local_worker" if isinstance(self._decoder,_Worker) else "in_process"

    def observe(self,yaw_deg,target_deg,direction=1):
        result=dict(camera=self.camera,valid=False,estimate_deg=None,error_deg=None,
                    confidence=0.,frame_id=None,sequence=None,observed_board_ns=None)
        if not all(map(math.isfinite,(yaw_deg,target_deg,direction))):
            return dict(**result,reason="invalid_input")
        if self._decoder is None:
            return dict(**result,reason="closed")
        view=self._frame(float(yaw_deg),float(direction))
        if view is None:
            return dict(**result,reason="missing_view")
        begin=time.perf_counter_ns()
        match=self._decoder(view)
        result.update({k:view[k] for k in ("frame_id","sequence","observed_board_ns")})
        result.update(match,latency_ms=(time.perf_counter_ns()-begin)/1e6)
        if result["valid"]:
            result["error_deg"]=wrap(float(target_deg)-result["estimate_deg"])
        return result

    def close(self):
        if isinstance(self._decoder,_Worker):
            self._decoder.close()
        self._decoder=None

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()
