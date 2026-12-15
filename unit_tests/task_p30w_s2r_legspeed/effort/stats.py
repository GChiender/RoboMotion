from pathlib import Path
import csv
import numpy as np
def rows(name,**kw):
    with (Path(__file__).parent/'正式'/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in kw.items())]
def rms(rows,field):return np.sqrt(np.mean([float(r[field])**2 for r in rows]))
def nums(r,*keys):return ' '.join(f'{float(r[k]):.4f}' for k in keys)
if __name__=='__main__':
    for ms in (20,480):
        for r in rows('汇总',ms=ms):
            print(ms,r['arm'],nums(r,'hip_v','thigh_v','calf_v','leg_v','wheel','hip','leg8','gyro','tilt','act_r','act_pd','peakN'))
        for name in ('hip','thigh','calf','wheel'):
            seq=[r for r in rows('基线力矩',ms=ms) if ('foot' if name=='wheel' else name) in r['axis']]
            print(ms,name,'pd0,pd5,same,act,history',*(round(rms(seq,k+'_scaled_err'),4) for k in ['pd0','pd5','same','act','history']))
            for label,fields in [('力矩通道',['state','age','read']),('力学',['drive','contact','other','free'])]:
                seq=rows(label,ms=ms,group=name)
                k='dv' if label=='力学' else 'scaled_err'
                print(label,*[round(sum(float(r[x+'_share'])*float(r[k])**2 for r in seq)/len(seq)/rms(seq,k)**2,4) for x in fields])
    print(rows('原点'))
    for clip in ['B02','B03','B04','B05']:
        print(clip,[nums(r,'initial_gap_mm','peak_N','loaded_fraction') for r in rows('接地',clip=clip,arm='raw',ms=20)])
        print(clip,[nums(r,'leg_v','wheel','leg8','gyro','tilt') for r in rows('轨迹',clip=clip,ms=480) if r['arm'] in ('raw','J06','J24','J59')])
