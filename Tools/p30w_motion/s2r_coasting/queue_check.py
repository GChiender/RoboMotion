"""Rebuild U queue results entirely from the portable record."""
from pathlib import Path
import base64
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import sys
import tempfile
from unittest.mock import patch
from s2r_refuge.fleet_check import check_one,write
from . import queue as q


def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')


def names(site):
    return [site+'-nominal.db']+[f'{site}-nominal-{k}.png' for k in (1,2,3)]


def pack(src,dest):
    cfg=q.design()
    q.need(json.loads((src/'设计.json').read_bytes())==cfg,'inputs')
    hashes=json.loads((src/'回执.json').read_bytes())
    dest.mkdir()
    for folder in ('轨迹','附件'):
        (dest/folder).mkdir()
    attachments={}
    for (site,case),h in zip(cfg['jobs'],hashes,strict=True):
        job=site+'-'+case
        raw=gzip.decompress((src/site/(job+'.json.gz')).read_bytes())
        q.need(q.digest(raw)==h and b'\n' not in raw,'source hash')
        (dest/'轨迹'/(job+'.jsonl')).write_bytes(raw+b'\n')
        if case=='nominal':
            with (dest/'附件'/(site+'.jsonl')).open('x') as f:
                for name in names(site):
                    data=(src/site/name).read_bytes()
                    attachments[name]=q.digest(data)
                    print(json.dumps(dict(name=name,sha256=attachments[name],
                                          data=base64.b64encode(data).decode())),file=f)
    save(dest/'设计.json',dict(cfg,hashes=hashes,attachments=attachments))
    return audit(dest,dest)


def restore(src,folder,site,hashes):
    with (src/'附件'/(site+'.jsonl')).open() as f:
        for name,line in zip(names(site),f,strict=True):
            item=json.loads(line)
            q.need(item['name']==name and item['sha256']==hashes[name],'attachment identity')
            (folder/name).write_bytes(q.decode(item))


def check(args):
    src,scene,legs,case,h,attachments=args
    site=scene['id']
    record='轨迹/'+site+'-'+case+'.jsonl'
    line=(src/record).read_bytes()
    raw=line[:-1]
    q.need(line.endswith(b'\n') and q.digest(raw)==h,'record hash')
    result=json.loads(raw)['result']
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        folder=root/site
        folder.mkdir()
        if case=='nominal':
            restore(src,folder,site,attachments)
        (folder/(site+'-'+case+'.json.gz')).write_bytes(gzip.compress(raw,compresslevel=1,mtime=0))
        with patch.object(q.ledger.route,'itinerary',lambda s: legs if s==scene else None):
            row=check_one((root,scene,case,result))
    row.pop('trace_sha256')
    row.update(source=record,ms=result['ms'],route_tasks=q.tasks(scene,legs),
               route_sha256=q.digest(json.dumps(legs).encode()),device=0,authorized=0)
    points=[dict(site=site,case=case,station=r['station'],ms=r['ms'],result=r['result'],
                 truth=r['truth'],x_m=r['position'][0],y_m=r['position'][1],error_m=r['error'],
                 file=r['file'],sha256=attachments[r['file']]) for r in result['observations']]
    return row,points


def audit(src,out):
    plan=json.loads((src/'设计.json').read_bytes())
    hashes=plan.pop('hashes')
    attachments=plan.pop('attachments')
    q.need(plan==q.design() and set(attachments)=={k for s in q.SITES for k in names(s)},'roster')
    jobs=[(src,plan['maps'][site],plan['routes'][site],case,h,attachments)
          for (site,case),h in zip(plan['jobs'],hashes,strict=True)]
    with ProcessPoolExecutor(6) as pool:
        results=list(pool.map(check,jobs))
    rows=[r for r,_ in results]
    points=[p for _,ps in results for p in ps]
    write(out/'明细.csv',rows)
    write(out/'点检.csv',points)
    passed=[r for r in rows if r['verified'] and r['reported_passed']]
    failed=[r['source'] for r in rows if r not in passed]
    count={case:sum(r['case']==case for r in passed) for case in q.ledger.CASES}
    totals={k:sum(r[k] for r in passed) for k in ('events','samples','db_events','receipts','panels','alarms')}
    summary=dict(model='SE2',device=False,authorized=False,jobs=len(rows),verified=len(passed),
                 by_case=count,failed=failed,totals=totals)
    for key in ('home_error_m','min_clearance_m','trigger_ms','stop_ms','stop_dist_m'):
        values=[r[key] for r in passed if r[key] is not None]
        summary[key]=[min(values),max(values)] if values else None
    save(out/'汇总.json',summary)
    print(summary,flush=True)
    q.need(not failed and len(points)==96 and count==dict(nominal=32,link=32),'failed queue')
    (out/'复盘.md').write_text(f"""# U801–U832 离线 Agent 巡检

正常任务 {count['nominal']}/32 完成三站点检和返航，共核对 {len(points)} 张合成面板。最大返航平面误差 {max(summary['home_error_m'])*100:.2f} cm。

失联任务 {count['link']}/32 进入 REVIEW 并停止，计作中止，不能算作巡检完成。在模拟时钟 {summary['trigger_ms']} ms 触发失联，从触发到停稳的最小、最大时长为 {summary['stop_ms']} ms，最大停距 {max(summary['stop_dist_m'])*100:.3f} cm。每图只测同一种早期失联，未覆盖后续站点失联。

两组共核验 {totals['events']} 个控制事件和 {totals['samples']} 个平面状态。冻结四段规划路线，使用原调度和签收逻辑。无移动行人、实机指令或外部模型调用。仅验证 SE2 平面调度，无法证明三维稳定性、真实视觉识别或设备安全。

明细.csv 每行 source 指向一条 JSONL，raw_sha256 校验去掉末尾换行的原始 JSON 字节。附件下每图一条 JSONL 文件，四行依序保存原始 SQLite 和三张 PNG 的文件名、SHA256 与 Base64。运行上一层 replay.sh 可从这些文件重建临时目录并核验，复算时需保留同版本的工程与地图输入。
""")
    return summary


def verify(src):
    src=Path(src)
    expected={src/n for n in ('明细.csv','点检.csv','设计.json','复盘.md','汇总.json','轨迹','附件')}
    expected.update(src/'附件'/(s+'.jsonl') for s in q.SITES)
    expected.update(src/'轨迹'/(s+'-'+case+'.jsonl') for s in q.SITES for case in q.ledger.CASES)
    q.need(not src.is_symlink() and set(src.rglob('*'))==expected and
           all(not p.is_symlink() and (p.is_dir() if p.name in ('轨迹','附件') else p.is_file())
               for p in expected),'unexpected inventory')
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        audit(src,out)
        for p in out.iterdir():
            q.need(p.read_bytes()==(src/p.name).read_bytes(),p.name)


if __name__=='__main__':
    dict(pack=pack,verify=verify)[sys.argv[1]](*map(Path,sys.argv[2:]))
