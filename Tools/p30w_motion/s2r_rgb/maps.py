"""Offline audit for the archived P30W Agent patrol suite."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sqlite3
import struct
import xml.etree.ElementTree as ET

import numpy as np

from patrol30.extra import extra
from patrol30.scenes import scenes


def require(value, reason):
    if not value:
        raise ValueError(reason)


def footprint(size, boxes):
    """Hash exact decimetre occupancy, invariant under the eight planar symmetries."""
    def grid(values):
        a = np.asarray(values) * 10
        require(np.allclose(a, np.rint(a), atol=1e-8, rtol=0), 'off-grid geometry')
        return np.rint(a).astype(int)

    w, h = grid(size)
    cells = np.zeros((h, w), dtype=bool)
    for box in boxes:
        x, y, u, v = grid(box[:4])
        require(0 <= x < u <= w and 0 <= y < v <= h, 'invalid bounds')
        cells[y:v, x:u] = True
    variants = [np.rot90(g, k) for g in (cells, np.fliplr(cells)) for k in range(4)]
    data = min(struct.pack('>II', *g.shape) + np.packbits(g).tobytes() for g in variants)
    return sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f'SHA256 mismatch: {path}')
    return data


def model(xml, layout):
    """Match geometry to the plan, then fingerprint the remaining model and material."""
    root = ET.fromstring(xml)
    world = root.find('worldbody')
    x, y = layout['size']
    walls = [(-.1, 0, 0, y, 2.5), (x, 0, x+.1, y, 2.5),
             (0, -.1, x, 0, 2.5), (0, y, x, y+.1, 2.5)]
    rects = walls + layout['boxes']
    require(len(world.findall('geom')) == len(rects)+1, 'wrong geometry count')
    floor = world.find('geom[@name="floor"]')
    require(floor is not None and floor.get('type') == 'plane', 'floor')
    materials = set()

    def same(text, target):
        values = list(map(float, text.split()))
        require(len(values) == 3 and np.allclose(values, target, atol=1e-8, rtol=0), text)

    for k, (a, b, c, d, h) in enumerate(rects):
        g = world.find(f'geom[@name="room_{k}"]')
        require(g is not None and g.get('type') == 'box', f'room_{k}')
        same(g.get('pos'), [(a+c)/2, (b+d)/2, h/2])
        same(g.get('size'), [(c-a)/2, (d-b)/2, h/2])
        materials.add(tuple(sorted((n, v) for n, v in g.attrib.items() if n not in ('pos','size','name'))))
        world.remove(g)
    require(len(materials) == 1, 'nonuniform room geometry attributes')
    base = world.find('body[@name="base_link"]')
    same(base.get('pos'), [*layout['start'], .6])
    base.set('pos', 'start')
    return sha256(ET.tostring(root) + json.dumps(sorted(materials)).encode()).hexdigest()


# Historical archive pins, to detect changes even if a local manifest was rewritten.
MANIFEST = '9142cca3d8cbf8049badcf965db6658c98e671250d7873486ade0b9aa7927b1f'
AGED_CONFIG = '02f55f9a27458a4d593f6a6577127d4cbd6b2dd82b60e55bec2870ce3ccc8f13'
AGED_RESULTS = '30c105c616766b041c7db5a97480132112e58dbad75e3020b6938e49f3a10b68'


def audit(source, aged):
    source, aged = source.resolve(), aged.resolve()
    manifest = checked(source/'SHA256SUMS', MANIFEST).decode().splitlines()
    pins = {line[66:]: line[:64] for line in manifest}

    def read(name):
        return checked(source/name, pins[name])

    code = Path(__file__).resolve().parents[1]
    frozen = '验收证据/frozen.sha256'
    files = {Path(line[66:]).name: line[:64] for line in read(frozen).decode().splitlines()}
    for name, expected in files.items():
        checked(code/'patrol30'/name, expected)
    dev, new = '全身调度_v5', '新图复验/v5'
    controller = json.loads(read(dev+'/controller.json'))
    require(controller == json.loads(read(new+'/controller.json')) and
            controller['sha256'] == files['coupled.py'], 'controller drift')
    timed = json.loads(checked(aged/'controller.json', AGED_CONFIG))
    require(timed['frozen_sha256'] == pins[frozen], 'frozen control differs')
    checked(code/'s2r_cycle/rooms.py', timed['adapter_sha256'])

    db = '巡检索引.sqlite3'
    read(db)
    with sqlite3.connect((source/db).as_uri()+'?mode=ro&immutable=1', uri=True) as con:
        index = con.execute('SELECT scene,name,family,geometry,xml FROM environments ORDER BY scene').fetchall()
        returns = dict(con.execute("SELECT model,sum(returned) FROM runs WHERE model LIKE 'v%' GROUP BY model"))
    con.close()
    specs = {s['id']: s for s in scenes()+extra()}
    ids = [f'P{i:02}' for i in range(1,37)]
    require([r[0] for r in index] == ids == list(specs), 'map set')
    runs = {}
    images = {}
    for label, data, keys in [(dev, read(dev+'/results.json'), ids[:30]),
                              (new, read(new+'/results.json'), ids[30:]),
                              ('aged', checked(aged/'results.json', AGED_RESULTS), ids)]:
        records = json.loads(data)
        require(sorted(r['id'] for r in records) == keys, label)
        images[label] = {r['id']: [img['file'] for img in r['images']] for r in records}
        runs[label] = dict(count=len(records), passed=sum(r['passed'] for r in records),
                           accepted=sum(r['accepted'] for r in records),
                           planned=sum(r['actions'] for r in records), sha256=sha256(data).hexdigest())

    rows, common, panels = [], set(), {}
    for sid, name, family, geometry, xml in index:
        layout = json.loads(read(geometry))
        require(all(layout[k] == v for k, v in specs[sid].items()) and
                layout['name'] == name and layout['family'] == family, sid)
        common.add(model(read(xml), layout))
        group = dev if sid <= 'P30' else new
        expected = [f'{sid}-{i}.png' for i in range(1,4)]
        require(images[group][sid] == images['aged'][sid] == expected, f'{sid} station IDs')
        for png in expected:
            baseline = read(group+'/'+png)
            digest = sha256(baseline).hexdigest()
            checked(aged/png, digest)
            panels[png] = digest
        x, y = layout['size']
        rows.append(dict(id=sid, name=name, family=family, group='开发' if group==dev else '冻结后同类复验',
                         width_m=x, depth_m=y, area_m2=x*y, boxes=len(layout['boxes']),
                         footprint_sha256=footprint(layout['size'], layout['boxes']),
                         map_file=geometry, map_sha256=pins[geometry], xml_file=xml, xml_sha256=pins[xml],
                         identical_panels=len(expected)))
    require(len(common) == 1, 'inconsistent physical model or sensors')
    count = len(set(r['footprint_sha256'] for r in rows))
    require(count == 36, f'only {count} distinct layouts')
    families = Counter(r['family'] for r in rows)
    require(sorted(families.values()) == [6]*6 and len(set(r['family'] for r in rows[30:])) == 6,
            'family split')
    summary = dict(source=str(source), aged=str(aged), manifest_sha256=MANIFEST, index_sha256=pins[db],
                   code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), frozen=files,
                   controller=controller, aged_controller=timed, aged_controller_sha256=AGED_CONFIG,
                   common_model_sha256=common.pop(), families=families, layouts=count,
                   boxes=sum(r['boxes'] for r in rows), returned_by_model=returns, runs=runs,
                   identical_panels=len(panels), panel_sha256=panels)
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='巡检30_20261212_01 的只读归档根')
    parser.add_argument('aged', type=Path, help='采样时差_巡检36_01 的只读归档根')
    parser.add_argument('out', type=Path, help='新建目录，禁止覆盖或写入归档')
    args = parser.parse_args()
    out = args.out.resolve()
    require(not any(out.is_relative_to(p.resolve()) for p in (args.source, args.aged)), 'output in archive')
    summary, rows = audit(args.source, args.aged)
    out.mkdir(parents=True, exist_ok=False)
    with (out/'布局清单.csv').open('x', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/'核验.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    runs = '\n'.join(f"| {k} | {v['passed']}/{v['count']} | {v['accepted']}/{v['planned']} |"
                     for k, v in summary['runs'].items())
    args_text = shlex.join([summary['source'], summary['aged'], str(out)+'_复跑'])
    note = f"""# P30W 巡检布局基线

已核对 36 张平地布局，含 {summary['boxes']} 个内部障碍盒。六个家族各 6 张，分别为{'、'.join(summary['families'])}。
P01–P30 各家族 5 张曾用于迭代控制器。P31–P36 各增 1 张作冻结后的同家族新布局复验。
两批均已用于采样时差试验。后续可用作回归，独立盲测需另取未参与开发的新地图。这里核对历史存档，未重跑动力学。

| 批次 | 通过地图 | 接受回执 / 计划动作 |
|---|---:|---:|
{runs}

## 指纹的范围

布局清单.csv 列出地图、原始 JSON 和 XML 的相对路径及哈希。area_m2 是围墙内总面积，boxes 不计外墙。
逐一核对 JSON 与生成定义、XML 中四道外墙、障碍盒的中心及半尺寸、起始位姿的平移分量。
按 0.1 m 格精确编码障碍物占据并集，非格点拒绝。以北向为行递增、东向为列递增。
对四种直角旋转及其镜像，将行列数分别编码为 4 字节大端无符号数，后接行优先高位在前的占据位串，末尾补零。
取字典序最小的字节串求 SHA-256。去掉名称、巡点、起点、障碍高度与拆分方式后仍有 36 个不同指纹。

## 物理与观察限制

去除已核对的墙体、障碍和起点位置后，模型与障碍材料属性一致。都是平面地板，XML 的 friction 属性为 0.5 0.5。
同一组传感器，无 XML 摄像机。巡检导航直接使用仿真真值位姿，横穿与遮挡按预设事件注入。
面板由 patrol30/mission.py 按固定种子生成并按颜色判别。两轮各 108 幅 PNG 逐文件相同，逐站哈希见核验.json。
s2r_cycle/rooms.py 仅将运动策略读取的关节与 IMU 数据分别滞后 2 和 5 ms。路由与防护继续使用当前仿真状态。
本组证据不覆盖不同地面、真实相机识别、实际定位误差、实机运行或未见环境家族。

## 复跑

在工程根、原 p30-sim2sim 环境执行。三个参数依次为只读巡检归档、只读时差归档、全新输出目录。再次复跑请更换末项。

```bash
PYTHONPATH=Tools/p30w_motion:Tools python -B -m s2r_rgb.maps {args_text}
```

脚本固定本批 SHA256SUMS、时差配置和结果的哈希，校验索引、36 对 JSON/XML、控制器与时差适配代码、结果汇总及逐站面板。
核验范围不含所有轨迹文件或整个归档签名。核验.json 保留对应来源及哈希。
"""
    (out/'布局基线.md').write_text(note, encoding='utf-8')
    print(out, 'layouts', summary['layouts'], 'panels', summary['identical_panels'])


if __name__ == '__main__':
    main()
