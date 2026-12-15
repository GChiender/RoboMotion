"""Compare independent encoding, timing, raw frame and event evidence."""
import csv,sys
from pathlib import Path
from collections import Counter
from .edge_sweep import SRC,roster,sha,require,TIMES

def check(root):
    def get(name):
        with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    light=get('照明')
    changes=get('变化')
    guard=get('追加否决')
    table={(r['site'],r['cam']):r for r in light}
    ledger={r['site']:r for r in roster()}
    require(sha((SRC/ledger['K610']['path']).parent.parent/'async.npz')==
            '0105d4b0934f28c2554e08f95cfb721e3fe3bd31554b5d3fe9a27391409a399d','async clock')
    require(len(table)==len(light)==64 and sum(int(r['frames']) for r in light)==270584,'coverage')
    for (s,c),r in table.items():
        ref=ledger[s]
        require(r['rgb']==ref['rgb'] and r['trace']==ref['trace'] and int(r['frames'])*2==int(ref['exact_frames']),'frozen')
        require(int(r['frames'])==sum(int(r[k]) for k in ('n00','n11','n20')) and
                r['old_first_ms']==r['new_first_ms'],'alarm clock')
    require(sum(int(r['n11']) for r in light)==1211 and sum(int(r['n20']) for r in light)==3,'tally')
    require([(r['site'],int(r['t_ms']),r['cam'],r['old'],r['new']) for r in changes]==[
        ('K610',ms,'0','2','0') for ms in TIMES],'changes')
    require(len({(r['site'],r['cam'],r['light']) for r in guard})==len(guard)==128,'pairs')
    for r in guard:
        t=table[r['site'],r['cam']]
        key={'1.25':'rgb','1.5':'paired_output'}[r['light']]
        require(t[key]==r['digest'] and t['frames']==r['frames'] and r['additional']=='0'
                and t['n11']==r['alarm'] and int(r['unknown'])==(int(t['n20']) if key=='rgb' else 0),'guard')
    lamps=get('边缘光照')
    require(len(lamps)==54 and all(float(r['cabinet_gap_m'])>0 for r in lamps),'geometry')
    oc=get('遮挡')
    extra=get('挡片否决')
    by_hash={(r['ms'],r['light'],r['width'],r['material']):r for r in extra}
    require(len(by_hash)==len(extra)==420 and len(oc)==240,'occlusion count')
    for x in oc:
        z=by_hash[x['ms'],x['light'],x['width'],x['material']]
        require((x['digest'],x['hidden'],x['vote'])==(z['digest'],z['hidden'],z['old']),'occlusion controls')
    hidden=[x for x in extra if x['hidden']=='1']
    require(len(hidden)==210 and sum(int(x['old_miss']) for x in hidden)==120 and
           sum(int(x['new_miss']) for x in hidden)==60,'missed targets')
    obs=get('控制')
    require(len(obs)==231 and sum(r['front']=='2' for r in obs)==15 and
            sum(r['in_hold']=='1' and r['permitted']=='0' for r in obs)==210,'stop')
    real=get('历史实录')
    require(Counter(r['vote'] for r in real)==Counter({'0':1411,'1':4,'2':18})
            and all(r['vote']==r['vote_new'] for r in real),'historical samples')
    require(all(r['ramp_l_new']!='0' and r['ramp_r_new']!='0' for r in real),'gradient')
    print('MATCH edge 32 rooms / 270584 exposures x 2 / 420 masks / 1433 real')

if __name__=='__main__':check(Path(sys.argv[1]))
