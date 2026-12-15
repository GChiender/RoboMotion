"""Read-only verification of machine, route, time, pose and restore evidence."""
from pathlib import Path
import json,sqlite3,runpy,csv
from contextlib import closing
from s2r_endtour.source import HERE as a,PRIOR as PARENT,PIN,sha
from s2r_endtour import timing,catalog,queue,merge,archive,vault
from s2r_endtour.view import render
from s2r_sameworld.audit import load
from s2r_continuum.core import read
def database(f):return closing(sqlite3.connect(f.as_uri()+'?immutable=1&mode=ro',uri=True))
def suites():
    old=runpy.run_path(str(PARENT/'verify.py'))['suites']()
    assert (old["tests"],old["groups"])==(1017,60)
    rows={}
    for source in ['prev0','prev1','current']:
        lines=(a/(source+'.log')).read_text().splitlines()
        assert len(lines)%4==0 and lines
        for i in range(0,len(lines),4):
            name,d=lines[i].split()
            path=Path(d);report=load(path/'run.json')
            raw=(path/'stderr.log').read_text().splitlines()
            assert name not in rows and raw[-1]=='OK' and report['returncode']==0 and report['phase']=='regression'
            assert raw[-3].split()[1]==lines[i+1].split()[1] and not any(' ... skipped ' in x for x in raw)
            rows[name]=int(raw[-3].split()[1])
    assert set(rows)==set((a/'suites.txt').read_text().splitlines())
    return dict(parent_previous=old["tests"],tests=sum(rows.values()),groups=len(rows),new=sum(n for k,n in rows.items() if k.startswith(a.parent.name+'/')))

def verify():
    assert sha(PARENT.parent/'SHA256SUMS')==PIN
    stats=suites()
    from s2r_endtour import patrol
    panel=load(a/'三十类/结果.json')
    assert patrol.replay(None,30,'all',None)==panel and panel['missions']==150
    from s2r_endtour import certify
    controls=certify.audit()
    assert controls['cases']==35
    for group in archive.GROUPS:
        for line in (a.parent/group/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ',1)
            p=Path(name)
            assert not p.is_absolute() and p.resolve().is_relative_to(Path.cwd()) and sha(p)==digest
    from contextlib import redirect_stdout
    import io
    with redirect_stdout(io.StringIO()):matches=timing.cross()
    summary=load(a/'评估/汇总.json')
    assert matches['pairs']==17940 and matches['columns']==38 and summary['measure']==load(a/'时钟/来源.json')
    assert queue.choose(900000) is None and queue.choose(1200000)['site']=='V708'
    assert load(a/'自动/调度.json')['request']==queue.choose(1200000)
    assert render(a)==(a/'长程返航.html').read_text()
    receipt=load(a/'回读.json')
    from s2r_endtour import gallery,extend
    assert gallery.render(a.parent)==(a/'环境地图册.html').read_text() and receipt['gallery_sha256']==sha(a/'环境地图册.html')
    pre=load(a/'补充演练/演练.json')
    assert not pre['remote_uploaded'] and pre['local_only'] and pre['manifests']==extend.reference(extend.inputs())
    db=a/'巡检.sqlite3'
    assert sha(db)==receipt['sqlite_sha256'] and sha(a/'长程返航.html')==receipt['view_sha256']
    assert not receipt['remote_uploaded'] and receipt['restored_trees']==66 and receipt['rebuilt_pages']==50
    raw=load(a/'本地原始锚点.json')
    assert not raw['remote'] and sha(vault.ROOT/'manifest.json')==raw['sha256']
    assert load(a/'原始恢复/回读.json')==dict(raw,restored=raw['files'],verified_bytes=raw['bytes'])
    with database(db) as d:
        assert d.execute('pragma integrity_check').fetchall()==[('ok',)]
        assert d.execute('SELECT count(*) FROM files').fetchone()==(receipt['files'],)
        assert d.execute('SELECT sum(rows) FROM sources').fetchone()==(receipt['csv_rows'],)
        assert d.execute('SELECT count(*),count(distinct family),count(distinct grid_cm),count(distinct shape_sha256) FROM series_worlds').fetchone()==(532,123,532,532)
        assert d.execute('SELECT count(*),sum(prior_orders),sum(complete),sum(complete=2),sum(stations),sum(pixels) FROM lasting_map').fetchone()==(32,51,summary['orders'],summary['return_twice'],summary['stations'],summary['main']['pixels'])
        assert d.execute('SELECT count(*),sum(pixels),sum(ticks) FROM lasting_proof').fetchone()==(35,summary['checked']['pixels'],summary['checked']['ticks'])
        assert d.execute('SELECT count(*) FROM lasting_axes').fetchone()==(summary['jobs']*16,)
        assert d.execute('SELECT count(*),sum(late) FROM lasting_clocks').fetchone()==(17940,summary['measure']['late'])
        assert d.execute('SELECT count(*),sum(bytes) FROM lasting_raw_inventory').fetchone()==(raw['files'],raw['bytes'])
        assert d.execute("SELECT count(distinct site),count(distinct family),count(*) FROM lasting_route").fetchone()==(532,123,2660)
        assert d.execute("SELECT count(distinct id),sum(packets) FROM lasting_telemetry").fetchone()==(3394,35975368)
        assert d.execute("SELECT sum(ok) FROM lasting_media").fetchone()==(283672,)
    index=load(a/'备份目录.json')
    assert index['batches']==79 and not index['remote_uploaded']
    return dict(**stats,route_runs=2660,telemetry=35975368,media=283672,device=False,online=False,worlds=532,types=123,layouts=summary['worlds'],
        simulated=summary['physical_runs'],orders=summary['orders'],both=summary['return_twice'],
        stations=summary['stations'],pending=summary['pending'],prior_recovered=summary['recovered'],
        prior_regressed=summary['regressed'],observed=matches,physics_checks=summary['checked'],
        original_files=raw['files'],original_bytes=raw['bytes'],backups=index['batches'],remote=False,
        paths=receipt['files'],rows=receipt['csv_rows'],sqlite_sha256=receipt['sqlite_sha256'])
if __name__=='__main__':print(json.dumps(verify(),ensure_ascii=False,indent=2))
