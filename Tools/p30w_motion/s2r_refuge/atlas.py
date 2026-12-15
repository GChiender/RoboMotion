"""Join the two models by layout, retaining their different assumptions. No network resources."""
from pathlib import Path
import base64,csv,gzip,hashlib,json,sys

ROOT=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_refuge'
def line(series):
    keep=series[::50]
    if keep[-1][0]!=series[-1][0]:keep.append(series[-1])
    return [[v[0],round(v[1],3),round(v[2],3)] for v in keep]

def combine(sites,rows):
    index={(r['site'],r['case']):r for r in rows}
    if len(index)!=len(rows) or set(index)!={(s,k) for s in sites for k in ('nominal','link')}:
        raise ValueError('missing or duplicate case')
    return index

def read(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def load_data():
    folder=ROOT/'fleet/整批'
    data=json.loads((folder/'设计.json').read_text())
    scenes=data['maps']
    if data['device'] or data['authorized'] or len(scenes)!=256:raise ValueError('scope')
    marks=combine(scenes,read(ROOT/'fleet/核验/明细.csv'))
    actual={r['site']:r for r in read(ROOT/'main/核验/任务.csv') if r['kind']=='direct_clear' and r['layout']=='new'}
    routes={r['site']:r for r in read(ROOT/'main/核验/路线.csv')}
    if len(routes)!=32 or routes.keys()!=actual.keys():raise ValueError('physical reference')
    out=[]
    for s,scene in scenes.items():
        main,link=marks[s,'nominal'],marks[s,'link']
        v=dict(id=s,name=scene['label'],family=scene['family'],size=scene['size'],start=scene['start'],
               points=scene['points'],boxes=scene['boxes'],track=[],photos=[],stop=link['stop_ms'],
               distance=link['stop_dist_m'],home=main['home_error_m'],clearance=main['min_clearance_m'],
               ok=main['verified']=='True',lost=link['verified']=='True',why=main['reason'],
               physics=actual[s]['strict']=='1' if s in actual else None,
               reason=actual[s]['reason'] if s in actual else '',gate=routes[s]['decision'] if s in routes else '')
        for entry in (main,link):
            case=entry['case']
            if not entry['trace_sha256']:
                if entry['verified']=='True':raise ValueError('unsigned success')
                continue
            f=folder/s/(s+'-'+case+'.json.gz')
            content=f.read_bytes()
            if hashlib.sha256(content).hexdigest()!=entry['trace_sha256']:raise ValueError('trace')
            rec=json.loads(gzip.decompress(content))
            result=rec['result']
            if (result['id'],result['case'])!=(s,case) or len(rec['trace'])!=int(entry['samples']):raise ValueError('case')
            if case=='nominal':
                v['track']=line(rec['trace'])
                for i,x in enumerate(result['observations'],1):
                    file=s+'-nominal-'+str(i)+'.png'
                    if x['file']!=file or x['station']!=i:raise ValueError('panel')
                    v['photos'].append([x['ms'],x['result'],base64.b64encode((folder/s/file).read_bytes()).decode()])
        out.append(v)
    return out

def render():
    payload=json.dumps(load_data(),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    return Path(__file__).with_name('atlas.html').read_text().replace('__PAYLOAD__',payload)

if __name__=='__main__':
    text=render()
    with Path(sys.argv[1]).open('x',encoding='utf8') as stream:stream.write(text)
    print(hashlib.sha256(text.encode()).hexdigest(),len(text.encode()))
