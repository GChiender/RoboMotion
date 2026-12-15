"""Read-only consistency check against original P75 references. No server connection."""
from check_api import TASKS,PIN,HERE,sha
import csv,json,sys
assert __debug__ and sha(TASKS)==PIN
doc=json.loads((HERE/(sys.argv[1]+'.json')).read_text())
assert doc['ok'] and not doc['failed'] and doc['reference']==PIN and doc['script']==sha(HERE/'check_api.py')
assert doc['host']=='http://127.0.0.1:18765'
checks=doc['checks']
assert [r['phase'] for r in checks if r['check']=='passed']==['clear','common_low','manual','invalid']
with TASKS.open(encoding='utf-8-sig') as f:
    expected={r['case']:r for r in csv.DictReader(f) if r['site']=='P75'}
for case in ('clear','common_low'):
    v={r['check']:r for r in checks if r['phase']==case}
    assert v['single_step']['ms']==20 and v['single_step']['q_len']==v['single_step']['v_len']==16
    assert v['rate_pause']['echo']==v['rate_pause']['rate']==16
    assert 20<v['rate_pause']['ms']<v['freeze_match']['ms']==int(expected[case]['ms'])
    fields=doc['comparisons'][case]
    for key in ('trace','log','rgb','receipt','tape','scan_sha','outcome','reason','stop_ms','frames','ms'):
        assert fields[key]['match'] and str(fields[key]['actual'])==fields[key]['expected']==expected[case][key]
    print(case,fields['outcome']['actual'],fields['reason']['actual'],fields['ms']['actual'],len(fields),'matches')
assert sum(x['check']=='reset' for x in checks)==5
assert sum(x.get('status')==409 for x in checks)==2
assert sum(x.get('status')==400 for x in checks)==5
assert sum(x.get('status')==403 for x in checks)==2
manual={r['check']:r for r in checks if r['phase']=='manual'}
assert manual['renewed_drive']['samples'][-1]==[.25,0,0]
assert manual['read_only_lost_heartbeat']['ms']>manual['zero']['ms']>manual['drive_timeout']['ms']
assert 1.5<=manual['read_only_lost_heartbeat']['elapsed_s']<4
print('P75 loopback API checks passed')
