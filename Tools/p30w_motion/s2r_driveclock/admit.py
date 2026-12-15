"""Offline, unpowered P30W session screening. No pass without external ground truth."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys

import numpy as np
from s2r_transfer import sessions as s
from s2r_transfer.sessions import LEGS, LIMIT, MS, PAD, require

# Use the historical analysis' original P30W phase detector.
STUDY = Path(__file__).resolve().parents[3] / 'unit_tests/task_p30w_sim_real'
previous_path = sys.path.copy()
try:
    sys.path[:0] = [str(STUDY/'cycles'), str(STUDY)]
    from cycle import boundaries
    require(Path(boundaries.__code__.co_filename).resolve()==STUDY/'cycles/cycle.py','cycle source')
finally:
    sys.path[:] = previous_path

HISTORY = s.BASE/'P30W_运动采集'/s.SOURCES['A'][0]
OLD_SEAL = '0fd58e914a60952229f4ef4a847670481948a42d588b23fd36830abb6dbdf3e0'
OLD = {item[1] for item in s.SOURCES.values()}
MIN_NEW_NS = 1797148800*1000*MS  # After the original development captures
FIELDS = ('rise_ns','hold_ns','sit_ns','release_ns','duration_ns','imu_gaps','state_gaps',
          'target_gaps','imu_board','imu_host','state_board','state_host','target_board','target_host',
          'status_issues','candidate','eligible','reason')


def evaluate(d, lower=None, upper=None):
    t, q = d['target_board_ns'], d['target']
    kp = q[:,LEGS,3]
    starts = np.flatnonzero((kp[:-1]==0).all(axis=1) & (kp[1:]==500).all(axis=1))+1
    result = []
    for i in starts:
        if lower is not None and not lower <= t[i] <= upper:
            continue
        row = dict.fromkeys(FIELDS,'')
        row.update(rise_ns=int(t[i]), candidate=0, eligible=0, gaps=[])
        result.append(row)
        try:
            a,b,c,z = boundaries(t,q,t[i])
            row.update(hold_ns=b,sit_ns=c,release_ns=z,duration_ns=c-b,candidate=1)
            issues = []
            if c-b < 5000*MS:
                issues.append('short_hold')
            # A neighbouring movement in either two-second pad confounds rest.
            pad = ((a-PAD <= t)&(t<a)) | ((z<=t)&(t<z+PAD))
            if np.any(kp[pad]!=0):
                issues.append('pad_motion')
            audit = s.audit(d,a-PAD,z+PAD)
            for k,stream in audit['streams'].items():
                row['gaps'].extend(dict(stream=k,**g) for g in stream['gaps'])
                row[k+'_gaps'] = len(stream['gaps'])
                row[k+'_board'] = sum(not 0 < g['board_ns'] <= LIMIT[k]*MS for g in stream['gaps'])
                row[k+'_host'] = sum(not 0 <= g['host_ns'] <= 20*MS for g in stream['gaps'])
                if not stream['boundary_ok']:
                    issues.append(k+'_pad_short')
                if stream['gaps']:
                    issues.append(k+'_gap')
            bad = [key for key in ('bad_state_rows','bad_heart_rows','bad_heart_steps') if audit[key]]
            if audit['same_imu_ms_max']>=100:
                bad.append('imu_frozen')
            if audit['quaternion_error_max']>=.02:
                bad.append('quaternion')
            row.update(status_issues='|'.join(bad),eligible=int(audit['ok'] and not issues),
                       reason='|'.join(issues+bad) or 'board_candidate')
        except ValueError as exc:
            row['reason'] = str(exc)
    return result


def read_chunk(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==digest,'chunk hash '+path.name)
    rows = {k:[] for k in LIMIT}
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        for line in stream:
            wall,host,topic,payload = json.loads(line)
            k = s.TOPICS.get(topic)
            if k in rows:
                stamp,data = s.decode(k,bytes.fromhex(payload))
                rows[k].append((stamp,host,data))
    out = {}
    for k,v in rows.items():
        require(v,'missing '+k+' in '+path.name)
        t,h,values = zip(*v)
        out[k+'_board_ns'] = np.asarray(t,dtype='i8')
        out[k+'_host_mono_ns'] = np.asarray(h,dtype='i8')
        out[k] = np.asarray(values,dtype='f8')
        require(np.isfinite(out[k]).all(),'non-finite '+k)
    return out


def seal(root):
    path = root/'封存校验.sha256'
    require(not path.is_symlink() and not (root/'raw').is_symlink(),'symlink')
    content = path.read_bytes()
    hashes = {}
    for line in content.decode().splitlines():
        digest,rel = line.split('  ',1)
        rel = rel.removeprefix('./')
        if rel=='session.json' or rel.startswith('raw/'):
            require(rel not in hashes and re.fullmatch('[a-f0-9]{64}',digest),'bad manifest')
            require(rel=='session.json' or re.fullmatch(r'raw/\d{6}\.jsonl\.gz',rel),'raw name')
            require(not (root/rel).is_symlink(),'link in source')
            hashes[rel] = digest
    meta = (root/'session.json').read_bytes()
    require(hashlib.sha256(meta).hexdigest()==hashes.pop('session.json'),'session hash')
    z = json.loads(meta)
    require(z['device']==s.DEVICE and z['urdf_sha256']==s.SHA and z['source_kind']=='real'
            and re.fullmatch('[a-f0-9]{32}',z['capture_id']),'wrong source')
    names = [f'raw/{i+1:06d}.jsonl.gz' for i in range(len(hashes))]
    files = sorted(str(p.relative_to(root)) for p in (root/'raw').iterdir())
    require(names and names==sorted(hashes)==files,'unexpected source inventory')
    require(len(set(hashes.values()))==len(names),'duplicate chunk')
    return z['capture_id'],hashlib.sha256(content).hexdigest(),hashes


def blocks(root, names, hashes):
    # Chunks on the historical device are only ~20 s. Allow a complete 5 s
    # stand trial even when its first sample is the last sample of a chunk.
    parts = []
    for name in names:
        parts.append(read_chunk(root/name,hashes[name]))
        span = parts[-1]['target_board_ns'][-1]-parts[0]['target_board_ns'][0]
        if span>=30000*MS or name==names[-1]:
            block = {key:np.concatenate([part[key] for part in parts]) for key in parts[0]}
            parts.clear()
            yield block


def inspect_capture(root, *, history=False, expected_seal=None, prior=None):
    root = Path(root)
    ident,digest,hashes = seal(root)
    if history:
        require(root==HISTORY and digest==OLD_SEAL,'unrecognized history')
        names = sorted(hashes)[67:72]
    else:
        require(ident not in OLD,'development session')
        require(not set(hashes.values()).intersection(
            v for _,_,known in s.SOURCES.values() for v in known.values()),'old source')
        names = sorted(hashes)
    if prior:
        require(expected_seal==digest and prior['seal']!=digest,'holdout seal mismatch')
        require(ident!=prior['capture_id'] and not set(hashes.values()).intersection(
            prior['chunks'].values()),'capture reused')
    # Work in rolling blocks. Only count edges whose first sample is in the centre.
    before = None
    rows = []
    first = {}
    last = {}
    source = blocks(root,names,hashes)
    here = next(source)
    while here:
        after = next(source,None)
        for k in LIMIT:
            times = here[k+'_board_ns']
            first.setdefault(k,int(times[0]))
            require(last.get(k,0)<times[0] and np.all(np.diff(times)>0),'clock order '+k)
            last[k] = int(times[-1])
        merged = {k:np.concatenate([chunk[k] for chunk in (before,here,after) if chunk])
                  for k in here}
        rows.extend(evaluate(merged,int(here['target_board_ns'][0]),last['target']))
        before,here = here,after
    start = min(first.values())
    require(history or start>=MIN_NEW_NS,'predates study')
    if prior:
        require(start>prior['last_ns'],'overlap or reversed sessions')
    return dict(capture_id=ident,seal=digest,chunks={n:hashes[n] for n in names},
                first_ns=start,last_ns=max(last.values()),eligible=sum(x['eligible'] for x in rows),
                rows=rows,external_pose='UNVERIFIED',accepted=False,history=history)


def write(dest, records):
    dest.mkdir(parents=True,exist_ok=False)
    for role,r in records.items():
        with (dest/(role+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,FIELDS,lineterminator='\n')
            w.writeheader()
            w.writerows({k:item[k] for k in FIELDS} for item in r['rows'])
        # Assign each physical interval once, even when two pads overlap.
        keys = ('stream','before','after','board_ns','host_ns')
        intervals = {}
        for item in r['rows']:
            for g in item['gaps']:
                intervals.setdefault(tuple(g[k] for k in keys),[]).append(str(item['rise_ns']))
        with (dest/(role+'异常.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            out = csv.writer(f,lineterminator='\n')
            out.writerow((*keys,'all_rise_ns'))
            out.writerows((*k,'|'.join(v)) for k,v in intervals.items())
        with (dest/(role+'.json')).open('x') as f:
            json.dump(r,f,ensure_ascii=False,sort_keys=True,indent=2)
        print(role,r['eligible'],'eligible, external pose unverified, accepted=false')


def inputs(model, criteria):
    files = (model,criteria,Path(__file__),Path(s.__file__),STUDY/'cycles/cycle.py',
             STUDY/'study.py',s.URDF)
    require(all(p.is_file() and p.stat().st_size>0 for p in files),'empty freeze input')
    hashes = {}
    for key,path in zip(('model','criteria','admit','decode','cycle','study','urdf'),files):
        with path.open('rb') as f:
            digest = hashlib.sha256()
            for part in iter(lambda: f.read(1024*1024),b''):
                digest.update(part)
            hashes[key] = digest.hexdigest()
    require(hashes['urdf']==s.SHA,'urdf changed')
    return hashes


def freeze(first, seal_b, model, criteria):
    require(first['eligible']>=5 and not first['history'],'calibration needs five new groups')
    require(re.fullmatch('[0-9a-f]{64}',seal_b) and seal_b!=first['seal'],'invalid holdout seal')
    lock = dict(calibration=first,holdout_seal=seal_b,frozen=inputs(model,criteria))
    return json.dumps(lock,ensure_ascii=False,sort_keys=True,indent=2).encode()


def unseal(encoded, second, fingerprint, model, criteria):
    # No filesystem operation on the holdout path before checking the independent pin.
    require(isinstance(encoded,bytes) and hashlib.sha256(encoded).hexdigest()==fingerprint,
            'invalid freeze receipt')
    lock = json.loads(encoded)
    prior = lock['calibration']
    require(freeze(prior,lock['holdout_seal'],model,criteria)==encoded,'frozen inputs changed')
    return inspect_capture(second,expected_seal=lock['holdout_seal'],prior=prior)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode',required=True)
    for mode in ('history','calibrate','freeze','validate'):
        p = modes.add_parser(mode)
        if mode!='history':
            p.add_argument('capture',type=Path)
        p.add_argument('out',type=Path)
        if mode in ('validate','freeze'):
            p.add_argument('--model',type=Path,required=True)
            p.add_argument('--criteria',type=Path,required=True)
        if mode=='freeze':
            p.add_argument('--holdout-seal',required=True)
        if mode=='validate':
            p.add_argument('--lock',type=Path,required=True)
            p.add_argument('--fingerprint',required=True)
    args = parser.parse_args()
    if args.mode=='history':
        write(args.out,{'历史A':inspect_capture(HISTORY,history=True)})
        return 0
    if args.mode=='validate':
        second = unseal(args.lock.read_bytes(),args.capture,args.fingerprint,args.model,args.criteria)
        write(args.out,{'留出':second})
        print('two_session_board_candidates=',second['eligible']>=5)
        return 3
    first = inspect_capture(args.capture)
    write(args.out,{'标定':first})
    if args.mode=='calibrate':
        return 3
    lock = freeze(first,args.holdout_seal,args.model,args.criteria)
    with (args.out/'freeze.json').open('xb') as f:
        f.write(lock)
    print('freeze sha256',hashlib.sha256(lock).hexdigest())
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,OSError,KeyError) as exc:
        sys.exit('BLOCKED: '+str(exc))
