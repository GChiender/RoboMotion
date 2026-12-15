"""Read-only, standalone P30W layout index and offline review summary."""
import hashlib
import json
from pathlib import Path
import sys

from s2r_sweep import atlas as old
from s2r_sweep.atlas import read,require

HERE = old.TEST / "task_p30w_s2r_coast/main"
ENGLISH = {
    '乐器制造': 'Musical instruments',
    '交错仓廊': 'Offset aisles',
    '仓储物流': 'Warehouse logistics',
    '仪表装配': 'Instrument assembly',
    '传送架廊': 'Conveyor aisles',
    '低温分装室': 'Cold filling',
    '体育场馆': 'Sports',
    '公共区域': 'Public space',
    '农业温室': 'Greenhouse',
    '冷却水站': 'Cooling water',
    '冷链': 'Cold chain',
    '冷链分配': 'Cold chain distribution',
    '冷链装卸区': 'Cold chain loading',
    '制造车间': 'Manufacturing',
    '动力设备': 'Power equipment',
    '包装复核': 'Packaging review',
    '包装复秤': 'Packaging weighing',
    '包装辅材库': 'Packaging supplies',
    '医疗保障': 'Health support',
    '医疗后勤': 'Medical logistics',
    '印刷出版': 'Publishing',
    '印刷加工': 'Printing process',
    '印刷车间': 'Press room',
    '压印整备': 'Embossing',
    '双排封装站': 'Dual sealing lines',
    '周转筐清洗': 'Crate washing',
    '回折展廊': 'Gallery bends',
    '回收分拣': 'Recycling sorting',
    '回收清洗': 'Recycling wash',
    '回箱分拣': 'Return boxes',
    '园艺设施': 'Horticulture',
    '图书借阅': 'Library',
    '地质勘查': 'Geology',
    '垂直物流': 'Vertical logistics',
    '备料检验': 'Material inspection',
    '多柱大厅': 'Column hall',
    '天文观测': 'Astronomy',
    '小件分拣': 'Small item sorting',
    '小件烘干': 'Small item drying',
    '展馆巡查': 'Exhibition patrol',
    '工件清洁': 'Parts washing',
    '工具周转': 'Tool circulation',
    '工艺展示': 'Craft exhibit',
    '市政': 'Municipal',
    '广播电视': 'Broadcasting',
    '循环水泵站': 'Water circulation',
    '慢行交通': 'Slow traffic',
    '成品称重': 'Product weighing',
    '支架备料区': 'Bracket staging',
    '教育实训': 'Training',
    '文博展陈': 'Museum display',
    '料架盘点': 'Rack inventory',
    '暖通实验室': 'HVAC lab',
    '服务作业': 'Service',
    '服装制造': 'Clothing',
    '机电装配': 'Mechanical assembly',
    '机电设施': 'Mechanical facilities',
    '标本保藏': 'Specimens',
    '检验缓冲': 'Inspection buffer',
    '楼宇通道': 'Building aisle',
    '民航服务': 'Aviation',
    '气象观测': 'Weather',
    '水产养殖': 'Aquaculture',
    '水处理': 'Water treatment',
    '泵阀试验段': 'Pump valve test',
    '洁具包装': 'Sanitary packaging',
    '测试': 'Test',
    '消防救援': 'Fire rescue',
    '清洁设备库': 'Cleaning equipment',
    '滤材制造': 'Filter production',
    '灌装等候': 'Filling queue',
    '灭菌暂存间': 'Sterile storage',
    '烘焙工厂': 'Bakery',
    '物流': 'Logistics',
    '物流分拣环': 'Sorting loop',
    '环保回收': 'Environmental recycling',
    '电力计量间': 'Electrical metering',
    '电器返修间': 'Appliance repair',
    '电梯机房': 'Elevator plant',
    '电池检测': 'Battery testing',
    '电缆卷盘场': 'Cable reels',
    '留出': 'Holdout',
    '精密装配': 'Precision assembly',
    '精密装配间': 'Precision room',
    '纸品生产': 'Paper production',
    '织物晾置': 'Textile drying',
    '织造检验区': 'Weaving inspection',
    '能源': 'Energy',
    '舞台演艺': 'Stage',
    '衣物洗护': 'Laundry',
    '设备保养间': 'Maintenance',
    '试样周转库': 'Sample store',
    '车辆维保': 'Vehicle service',
    '轨道交通': 'Rail',
    '通信': 'Telecom',
    '通风站': 'Ventilation',
    '配电维护': 'Power distribution',
    '酿造': 'Brewing',
    '钢板堆场': 'Steel yard',
    '陶瓷周转': 'Ceramic transit',
    '陶瓷检测区': 'Ceramic test',
    '陶瓷生产': 'Ceramic production',
    '隧道运维': 'Tunnel',
    '零售商超': 'Retail',
    '食品仓储': 'Food storage',
    '食品检测室': 'Food testing',
    '餐饮烘焙': 'Catering bakery',
}
FILES = ('地图/地图.json','地图/目录.csv','地图/布局.csv','地图/分段.csv','汇总/调度.csv','汇总/积分.csv')
SITES = {'T'+str(i) for i in range(701,733)}
MODES = ('straight','pulse','predict')


def by_site(rows,expected):
    records = {r['site']:r for r in rows}
    require(len(rows)==len(records) and set(records)==expected,'inventory')
    return records


def collect(root=HERE):
    maps,index,layouts,segments,dispatch,scores = (Path(root)/f for f in FILES)
    records = old.collect()
    scenes = json.loads(maps.read_text())
    rows = read(index)
    require(len(rows)==320 and set(scenes)==SITES and len({r['grid_cm'] for r in rows})==320,'geometry')
    for a,b in zip(records,rows[:288],strict=True):
        require(all(a[k]==b[k] for k in old.FIELDS),'old index')
    meta = by_site(read(layouts),SITES)
    plans = read(segments)
    require({r['site'] for r in plans}==SITES,'segments')
    for r in rows[288:]:
        key = r['site']
        scene,header = scenes[key],meta[key]
        require(scene['id']==key and scene['hash']==header['wall'] and
                all(scene[k]==r[k]==header[k] for k in ('label','family')) and
                old.footprint(scene)==r['grid_cm']==header['grid_cm'],key+' identity')
        plan = old.assemble([b for b in plans if b['site']==key],scene,header,'buffer')
        geometry = {k:scene[k] for k in ('size','boxes','points','start')}
        records.append(dict(**r,**geometry,routes={'buffer':plan}))
    decisions = by_site(read(dispatch),SITES|old.EXPECTED)
    votes = [v for v in read(scores) if v['site'] in SITES]
    require(len(votes)==96 and all(v['phase']=='empty' and v['chosen'] in ('0','1') and
                                  v['device']=='0' for v in votes),'score data')
    for r in records:
        r['en'] = ENGLISH[r['family']]
        if not r['routes']:
            continue
        site = r['site']
        d = decisions[site]
        tests,passed = int(d['tests']),int(d['passed'])
        require(d['approved']==d['device']=='0' and 0<=passed<=tests,'dispatch')
        r['dispatch'] = dict(tests=tests,passed=passed,decision=d['decision'])
        if site in SITES:
            status = {v['strategy']:v['chosen']=='1' for v in votes if v['site']==site}
            require(set(status)==set(MODES) and sum(status.values())==passed and tests==3 and
                    d['decision']=='EMPTY_ONLY','empty votes')
            r['votes'] = [status[k] for k in MODES]
        else:
            require(tests==7 and d['decision']=='UNMARKED','S decision')
    return records


def render(root=HERE):
    data = json.dumps(collect(root),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    tpl = Path(__file__).with_name('atlas.html').read_text()
    require(tpl.count('__SCENES__')==1,'template')
    return tpl.replace('__SCENES__',data.replace('<',r'\u003c'))


def build(dest):
    html = render()
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'巡检布局.html').open('x') as f:
        f.write(html)
    with (dest/'目录.csv').open('xb') as f:
        f.write((HERE/FILES[1]).read_bytes())
    with (dest/'输入.sha256').open('x') as f:
        for p in (old.OLD_LIST,old.OLD_GEOMETRY,old.NEW/'地图.json',old.NEW/'布局.csv',
                  old.NEW/'分段.csv',Path(old.__file__),*(HERE/k for k in FILES)):
            print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(old.ROOT),sep='  ',file=f)


if __name__=='__main__':
    build(Path(sys.argv[1]))
