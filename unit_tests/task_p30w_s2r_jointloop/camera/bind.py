"""Bind relative path hashes, then close and verify both manifests."""
from pathlib import Path
import hashlib,json,sys
from s2r_jointloop import camera_run
from s2r_rgb.fresh import digest,verified,V,RAW,SOURCE
from s2r_transfer.sessions import URDF


def bind(out,tests):
    root=Path.cwd()
    lab=V.parents[1]
    sources=sorted((root/'Tools/p30w_motion/s2r_jointloop').glob('camera*.py'))
    sources.extend(root/'Tools/p30w_motion'/p for p in ('s2r_transfer/sessions.py','s2r_rgb/fresh.py',
                  's2r_rgb/inputs.py','s2r_contact/rgb_play.py','s2r_contact/rgb_graph.py','s2r_contact/rgb_kernel.py',
                  's2r_contact/rgb_history.py','s2r_recheck/rgb_clocks.py','s2r_recheck/rgb_live.py',
                  's2r_recheck/rgb_delivery.py','s2r_recheck/rgb_report.py','s2r_traction/rgb_gate.py'))
    assets=[V/'verified.json',V/'predictions.jsonl.gz',V/'policy10.py',V/'score10.py',
           V.parent/'v9/overlap9.py',V.parent/'v8/fair.py',V.parent/'v8/parts/shoe_labels.jsonl',
           V.parent/'eval/labels.jsonl',RAW/'原始文件.sha256',SOURCE/'session.json',URDF,
           out.parent/'时效分解01/fused2.jsonl',out.parent/'交付复核01/current_clocks.jsonl',
           out.parent/'交付复核01/old.jsonl',V.parent/'motion/结果.md']
    record=dict(worktree={str(p.relative_to(root)):digest(p) for p in sources},
                lab={str(p.relative_to(lab)):digest(p) for p in assets})
    for p,name in [('camera_run.py','setup.json'),('camera_clock.py','timing.json'),('camera_small.py','alternate.json')]:
        meta=json.loads((out/name).read_bytes())
        assert digest(Path(camera_run.__file__).with_name(p))==meta.get('code',meta.get('version'))
    with (out/'inputs.json').open('x') as fp:json.dump(record,fp,indent=2,ensure_ascii=False)
    for folder in (tests,out):
        dest=folder/'SHA256SUMS'
        with dest.open('x') as fp:
            for p in sorted(folder.rglob('*')):
                if p.is_file() and p!=dest:
                    assert not p.is_symlink()
                    fp.write(digest(p)+'  '+str(p.relative_to(folder))+'\n')


def verify(out,tests):
    verified()
    source=json.loads((out/'inputs.json').read_bytes())
    for key,root in [('worktree',Path.cwd()),('lab',V.parents[1])]:
        for k,d in source[key].items():assert digest(root/k)==d
    for folder in (tests,out):
        p=folder/'SHA256SUMS'
        records=p.read_text().splitlines()
        for row in records:
            d,name=row.split('  ',1)
            assert digest(folder/name)==d
        print(folder.name,len(records),digest(p))


if __name__=='__main__':
    out=Path(sys.argv[1]);tests=Path(__file__).resolve().parent
    if sys.argv[2]=='build':bind(out,tests)
    verify(out,tests)
