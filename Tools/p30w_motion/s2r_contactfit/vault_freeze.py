"""Add the six horizon source/plan files to the reviewed P101 local-only kit."""
from pathlib import Path
import sys,shutil,tarfile
from s2r_horizon import portable as p


def build(prior,output):
    src=Path(p.__file__).resolve()
    p.require(p.sha(src)=='499b1e3df539c41396538863d2223b740fd6a6aff5c62a1f13c6ae7a796d249a','runtime')
    base=p.pinned(prior,Path('inputs.json'),p.INPUTS)
    p.require(p.sha(prior/'supplement.tar')==base['supplement_sha256'],'prior archive')
    output.mkdir()
    shutil.copyfile(src,output/'portable.py')
    extra=[src.parent/(s+'.py') for s in ('__init__','trials','patrol','gate','geometry')]
    extra.append(Path.cwd()/'unit_tests/task_p30w_s2r_horizon/main/plan.md')
    rows=[r for r in base['rows'] if r['kind'] not in ('master','simulation')]
    with tarfile.open(output/'supplement.tar','x') as dst,tarfile.open(prior/'supplement.tar','r:') as orig:
        for entry in orig:
            p.require(entry.isfile() and entry.size<p.LIMIT and p.safe_text(orig.extractfile(entry).read()),'prior safety')
            dst.addfile(entry,orig.extractfile(entry))
        for source in extra:
            p.require(source==source.resolve() and p.safe_text(source.read_bytes()),'source')
            rel=source.relative_to(Path.cwd())
            p.relative(str(rel))
            item=tarfile.TarInfo(str(rel))
            item.size=source.stat().st_size
            item.mode=0o400
            with source.open('rb') as f:dst.addfile(item,f)
            rows.append(dict(p.record(source,rel),kind='horizon'))
    sim=[str(Path(r['path']).relative_to(p.SCENE)) for r in base['rows'] if r['kind']=='simulation' and
         not r['path'].endswith(('到位策略01/对照/逐图.csv','到位策略01/闭环/地图.json'))]
    sim+=['视觉/到位策略01/SHA256SUMS']
    sim+=['视觉/到位策略01/物理分支/'+name for name in
          ['冻结.json','分支.csv','来源.csv',*(f'P{i:02d}.npz' for i in range(1,23))]]
    sim+=['视觉/跨步复核01/'+name for name in ('任务/冻结.json','任务/地图.json','核验/任务.csv')]
    assert len(rows)==230 and len(sim)==60
    p.write(output/'inputs.json',dict(rows=rows,archive=sim,supplement_sha256=p.sha(output/'supplement.tar')))
    print(len(rows),len(sim),p.sha(output/'inputs.json'),p.sha(output/'supplement.tar'))


if __name__=='__main__':build(*map(Path,sys.argv[1:]))
