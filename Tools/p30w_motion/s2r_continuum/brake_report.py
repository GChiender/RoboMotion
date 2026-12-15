"""Quantitative diagnostics. Compare every episode with its own original MIT replay."""
from statistics import mean
from . import brake_lag
from .brake_run import save,write,TRAIN,TEST,ABORT,require,AXES,ARMS


def table(source,lag):
    rows=source['回放']; per=source['逐轴']
    metrics=('abs_deg','leg','wheel','tilt','gyro','yaw_rms')
    for label,keys in [('C',TRAIN),('C_nonaborted',TRAIN[:5]),('D',TEST)]:
        for arm in [name for name,_,_ in ARMS]+[m+str(c) for m in ('all','edge') for c in (0,1)]:
            if arm.startswith(('all','edge')):
                def select(r):return r['mask']==15 and r['key'] in keys and r['mode']+str(r['correct'])==arm
                selected=[r for r in lag['校时'] if select(r)]
                axes=[r for r in lag['校时逐轴'] if select(r)]
            else:
                selected=[r for r in rows if r['key'] in keys and r['arm']==arm]
                axes=[r for r in per if r['key'] in keys and r['arm']==arm]
            require(len(selected)==len(keys) and {r['key'] for r in selected}==set(keys)
                    and len(axes)==16*len(keys) and {(r['key'],r['axis']) for r in axes}==
                    {(k,a) for a in AXES for k in keys},'missing scores')
            vals={a:mean(r['rmse'] for r in axes if r['axis']==a) for a in AXES}
            errors={r['key']:r['abs_deg'] for r in selected}
            if arm=='base':baseline=vals;old=errors
            worst=max(AXES,key=lambda a:vals[a]/baseline[a])
            ratio=vals[worst]/baseline[worst]
            peak=max(r['peak_tilt'] for r in selected)
            avg={m:mean(r[m] for r in selected) for m in metrics}
            ok=(avg['abs_deg']<mean(old.values()) and max(errors.values())<=max(old.values()) and
                peak<15. and ratio<=1.1)
            yield dict(group=label,arm=arm,n=len(keys),improved=sum(errors[k]<old[k] for k in keys),
                 **avg,peak=peak,max_deg=max(errors.values()),worst_axis=worst,ratio=ratio,screen=int(ok))


def report(dest,out):
    lag=brake_lag.run(dest,out)
    scores=list(table(out,lag))
    save(dest/'汇总.csv',scores)
    gates={r['group']:r['screen'] for r in scores if r['arm']=='align0'}
    write(dest/'判定.json',dict(primary='align0',cohort=gates,candidate=all(gates[k] for k in ('C','D')),
             fitted=False,deploy=False,independent=False,mechanism='offline single impulse',extra='post-hoc'))
    (dest/'报告.md').write_text(document(scores,out,lag))


def document(scores,out,lag):
    key=lambda r,m:r['key']=='D9' and r['arm']==m
    ref,=[x for x in out['回放'] if key(x,'base')]
    patch,=[x for x in out['回放'] if key(x,'align0')]
    opp,=[x for x in out['回放'] if key(x,'reverse0')]
    e,=[x for x in out['分解'] if x['key']=='D9' and x['method']=='last']
    q,=[x for x in lag['校时'] if x['key']=='D9' and x['mode']=='all' and x['correct']==0 and x['mask']==15]
    require(abs(ref['err']-2.06549444467547)<1.e-9 and abs(q['err']-2.05339315741466)<1.e-9 and
            abs(patch['err']-1.52467152)<1.e-8 and abs(opp['err']-2.6425)<.0001 and
            abs(e['entry']-4.4558)<.0001 and abs(e['total']-ref['err'])<1.e-8,'diagnostic scope')
    arms=dict(base='原始',align0='临界前校准',reverse0='反向',align40='提前 40 ms',align80='提前 80 ms',
              edge0='只延后保持',all0='全程轮轴延后',all1='全程轮轴延后并校准')
    lines=['|组别|分支|改善段数|余转 MAE °|最差 °|腿 rad|轮 rad/s|三轴陀螺 rad/s|倾角 °|最差轴均值增幅|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in scores:
        if r['group']=='C_nonaborted' or r['arm'] not in arms:continue
        lines.append('|{group}|{name}|{improved}/{n}|{abs_deg:.4f}|{max_deg:.4f}|{leg:.4f}|{wheel:.4f}|{gyro:.4f}|{tilt:.4f}|{pct:.2f}%|'.format(
                  name=arms[r['arm']],pct=(r['ratio']-1)*100,**r))
    detail=['|动作|原标签|实测 °|基准误差 °|校准后 °|反向 °|四轮延后 °|合用 °|',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for k in TRAIN+TEST:
        data={r['arm']:r for r in out['回放'] if r['key']==k}
        test={r['correct']:r for r in lag['校时'] if r['key']==k and r['mask']==15 and r['mode']=='all'}
        vals=[data['base']['measured'],*(data[b]['err'] for b in ('base','align0','reverse0')),test[0]['err'],test[1]['err']]
        detail.append('|'+k+'|'+data['base']['status']+'|'+'|'.join(f'{z:+.4f}' for z in vals)+'|')
    template=(brake_lag.HERE/'解读.md').read_text()
    return template.replace('@@summary@@','\n'.join(lines)).replace('@@rows@@','\n'.join(detail))
