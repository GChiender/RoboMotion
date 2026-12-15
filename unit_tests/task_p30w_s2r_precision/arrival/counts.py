from pathlib import Path
import csv,sys
p=Path(sys.argv[1])
def read(k):
 return [r for f in [p/'复核',p/'限速复核'] for r in csv.DictReader((f/(k+'.csv')).open(encoding='utf-8-sig'))]
runs=read('任务');geo=read('到位')
for m in ['旧档','原方案','提前修正','侧差修正','末段限速']:
 rr=[r for r in runs if r['mode']==m]
 print(m,'completed',sum(int(x['strict']) for x in rr),len(rr),'rebound',sum(int(x['rebound_stops']) for x in rr),'photo',sum(int(x['photos']) for x in rr),'signed',sum(int(x['signed']) for x in rr),'acks',sum(int(x['steps']) for x in rr),'failures',[(x['site'],x['reason']) for x in rr if x['strict']=='0'])
 print('limits',sum(int(x['invalid_steps'])+int(x['invalid_restarts'])+int(x['over_steps']) for x in rr),'min_clear',min(float(x['clearance_m']) for x in rr),'changed',sum(int(x['changes'] or 0) for x in rr))
 for r in geo:
    if r['mode']!=m or (r['site'],r['step']) not in [('P31','14'),('P46','13'),('P46','14'),('P69','5'),('P38','7')]:continue
    print(r['site'],r['step'],*(round(float(r[k]),4) for k in ('command_zero_ms','request_error_deg','command_error_deg','after_zero_deg','physical_error_deg','decision_ms','estimate_deg','yaw_pad_deg','margin_deg','margin_mm')))
print(len(set(v['plant'] for v in runs)))
