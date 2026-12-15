"""Check all four windows and compare the blocked pair AND its successor, at the original control phase."""
from .factor import HERE,read,save,sha,require
from .reserve import windows,wait_for
from .pins import FRESH
from .score import observations,verify,timeline,MS,FIELDS
from pathlib import Path
import sys,json
def run(src,dest):
    info=json.loads((src/'配置.json').read_text())
    require(info['source']==FRESH==sha(HERE/'实测/整场.csv') and info['setup']==sha(HERE/'reserve.md')
       and info['code']==sha(Path(__file__).with_name('reserve.py')),'registration')
    frames=observations(2,None)
    full=read(HERE/'实测/整场.csv')[8:]
    orig=timeline(frames,[int(x['due_latency_ns']) for x in full])
    scores=[];ticks=[]
    for n,(start,on) in enumerate(windows()):
        rows=read(src/('窗口%d.csv'%n))
        block=orig[start:start+392]
        expected=[a['rx_ns']-block[8]['rx_ns'] for a in block]
        ids=[(4473+start+j)%5301 for j in range(392)]
        verify(rows,'overlap',0,ids,expected)
        if on==0:plain=rows
        else:plain=read(src/('窗口%d.csv'%(n-1 if n==1 else n+1)))
        sample=timeline(frames[:start+392],[int(r['due_latency_ns']) for r in rows],start)
        focus,=[j for j,a in enumerate(block) if a['rx_ns']-a['previous_ns']>=160*MS]
        for i,(a,x,p) in enumerate(zip(sample,rows,plain,strict=True)):
            h=block[i-1]
            pause=wait_for(h['rx_ns']-h['previous_ns'],expected[i]-expected[i-1]) if i and on else 0
            require(pause==int(x['reserve_ns'])<=int(x['wait_ns']),'hold')
            a.update(window=n,delay=on,delta=i-focus,measure_seq=ids[i],shift_ns=pause,
                     service_ns=int(x['service_ns']),wait_ns=int(x['wait_ns']),
                     primary_ns=int(x['primary_ns'])-int(x['decoded_ns']),
                     alarm=int(x['full0_alarm'])+int(x['full2_alarm']),
                     alarm_diff=sum(x[k]!=p[k] for k in ('first0_alarm','first2_alarm','full0_alarm','full2_alarm')),
                     diff=sum(x[k]!=p[k] for k in FIELDS),full_diff=sum(x[k]!=full[start+i][k] for k in FIELDS))
        hot=sample[8:]
        ticks.extend(hot)
        def ms(i,k):return round(sample[focus+i][k+'_ns']/MS,3)
        scores.append(dict(window=n,start=start,on=on,pairs=len(hot),seq=sample[focus]['seq'],
            late=sum(a['late'] for a in hot),worst_ms=min(a['slack_ns'] for a in hot)/MS,
            delay_ms=ms(1,'shift'),focus_ms=ms(0,'latency'),focus_primary=ms(0,'primary'),slack_ms=ms(0,'slack'),
            next_ms=ms(1,'latency'),next_slack_ms=ms(1,'slack'),
            diff=sum(x['diff'] for x in sample),alarms=sum(x['alarm_diff'] for x in sample),
            vs_continuous=sum(x['full_diff'] for x in hot)))
    dest.mkdir()
    save(dest/'对照.csv',scores);save(dest/'逐对.csv',ticks)
    for row in scores:print(row)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
