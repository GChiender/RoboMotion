import csv,json
from pathlib import Path
root=Path(__file__).parent/'正式'
def rows(k):return list(csv.DictReader((root/f'{k}.csv').open(encoding='utf-8-sig')))
fields='key end_cmd end_mean mean_rate_100 lead_mit_peak min_adjacent max_adjacent reverse_ms feedforward_packets'.split()
print(*fields)
for z in rows('动作'):
    if not z['hold']:continue
    print(z['key'],*[round(float(z[k]),4) if z.get(k) else '-' for k in fields[1:]])
print('signal mirrors',*[sum(int(z['main']) for z in rows('副本') if z['signal']==k) for k in ('imu','state','target')])
