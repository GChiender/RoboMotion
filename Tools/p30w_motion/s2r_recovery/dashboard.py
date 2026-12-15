"""Build a self-contained report from the four frozen crossing audits."""
import csv
import sys
from pathlib import Path
from html import escape

GROUPS = {"开发": 12, "复验": 84, "相位": 36, "净空": 12}
MODES = {"instant": "瞬时否决", "queued": "延迟测距", "alert": "加首级提示", "wide": "再扩宽预警"}
REASONS = {"complete": "完成", "hold_timeout": "等待超时",
           "action_timeout": "动作超时", "drift_displacement": "位移超限"}
PROVIDERS = {"hybrid": "混合架构", "gpt": "GPTAgent"}


def read(main):
    entries = []
    for group, count in GROUPS.items():
        path = main / (group + "核对") / "任务.csv"
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        if len(rows) != count or len({(x["site"], x["mode"]) for x in rows}) != count:
            raise ValueError(path)
        for x in rows:
            ok = int(x["strict"])
            overlap = int(x["occupied_permits"])
            if (x["group"] != group or ok != (x["reason"] == "complete")
                    or int(x["no_occupied_permit"]) != (ok and not overlap)):
                raise ValueError((path, x["site"]))
        entries.extend(sorted(rows, key=lambda x: x["site"]))
    return entries


def row(x):
    g, site, mode = x["group"], x["site"], x["mode"]
    status = "fail" if x["strict"] == "0" else "over" if int(x["occupied_permits"]) else "pass"
    result = REASONS[x["reason"]]
    if status == "over":
        result = "完成 · 有重叠"
    cells = [g, site, MODES[mode], PROVIDERS[x["provider"]], result, x["occupied_permits"],
             x["delay_ms"], x["zero_ms"], x["stable_ms"], format(float(x["after_entry_mm"]), ".2f")]
    data = dict(group=g, site=site, mode=mode, status=status, overlap=int(int(x["occupied_permits"]) > 0))
    attrs = " ".join(f'data-{k}="{escape(str(v))}"' for k, v in data.items())
    return f"<tr {attrs}>" + "".join(f"<td>{escape(v)}</td>" for v in cells) + "</tr>"


def build(main):
    entries = read(main)
    done = sum(int(x["strict"]) for x in entries)
    clean = sum(int(x["no_occupied_permit"]) for x in entries)
    layout = len({x["site"] for x in entries})
    cards = [("任务完成", done), ("完成且占道时无通行许可", clean), ("未完成", len(entries) - done)]
    stats = "".join(f'<div>{label}<strong>{value} / {len(entries)}</strong></div>' for label, value in cards)
    groups = "".join(f"<option>{name}</option>" for name in GROUPS)
    modes = "".join(f'<option value="{key}">{label}</option>' for key, label in MODES.items())
    return (PAGE.replace("@STATS@", stats).replace("@GROUPS@", groups).replace("@MODES@", modes)
            .replace("@COUNT@", str(len(entries))).replace("@LAYOUTS@", str(layout))
            .replace("@ROWS@", "\n".join(map(row, entries))))


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>P30W · 巡检横穿复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f6;color:#17303b;font:15px/1.6 system-ui,sans-serif}
main{max-width:1280px;margin:auto;padding:28px 3vw}h1{margin:0;font-size:28px}p{margin:6px 0}
section{display:flex;gap:1em;flex-wrap:wrap;margin:18px 0}section div{flex:1;min-width:160px;padding:12px 16px;background:white;border-top:3px solid #315883}
strong{display:block;font-size:24px}section div:nth-child(2){border-color:#08735e}section div:last-child{border-color:#b04730}
aside{background:#ffefd5;padding:10px 16px;color:#6f3b0c}details{margin:12px 0}summary,button,select{cursor:pointer}
form{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:18px 0 10px}
input,select,button{color:inherit;background:white;border:1px solid #98abb2;border-radius:5px;padding:6px 8px;font-size:14px}input{width:90px}
button{background:#183b4e;color:white}output{margin-left:auto;font-weight:bold}
article{max-height:58vh;overflow:auto;background:white}
table{border-spacing:0;font-size:14px;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:left;padding:9px 12px;border-bottom:1px solid #e2e8eb}
th{position:sticky;top:0;background:#183b4e;color:white}td:nth-child(n+6),th:nth-child(n+6){text-align:right}
td:nth-child(5){color:#08735e;font-weight:600}tr[data-status=fail] td:nth-child(5){color:#ac3225;background:#fff0ee}
tr[data-overlap="1"] td:nth-child(6),tr[data-status=over] td:nth-child(5){color:#895000;background:#fff3d9}
tbody tr:hover{background:#e0ebef}small{color:#395263}#empty{text-align:center;padding:15px}
</style>
<main><h1>巡检遇到横穿障碍后，能否停稳并恢复？</h1>
<p>P30W-C0-HW0D3　·　离线仿真　·　@LAYOUTS@ 张既有地图，@COUNT@ 次任务。下方统计随筛选变化。</p>
<section aria-live="polite">@STATS@</section>
<aside><b>完成任务仍可能短暂保留通行许可。</b> 净空计时修正后，12 次同图复跑全部完成，其中 K209 至 K212 的障碍在检测区内突然出现，仍有 1 至 3 个控制周期的重叠。仿真未验证实机安全性。</aside>
<details><summary>分组、控制与识别假设</summary>
<p>开发使用 F01–04。复验使用 F05–32，沿用冻结设定。相位使用 K201–212，错开出现时间。净空在查看相位结果后复跑同一批 K 图，保留 2 秒连续净空和 8 秒等待上限。地图均已见过，各组不能合并为独立通过率。</p>
<p>瞬时否决是假定的额外零延迟测距。其余方案每 40 ms 采样，交替延迟 60 和 20 ms 交付。首级提示只可否决，扩宽组在此基础上增加 120 mm 横向预警。仿真识别使用合成色标，按 D 场时序假设 30 ms 收齐、80% 服务耗时。两种 Agent 名称代表离线脚本提案，未运行云端调度。</p>
<p>完成需三站取证、停稳、返航及各项物理检查通过。重叠指障碍在虚拟检测区时保留通行许可的控制周期数，每周期 20 ms，不代表碰撞次数。</p></details>
<form>
<label>组别 <select id="group"><option value="">全部</option>@GROUPS@</select></label>
<label>方案 <select id="mode"><option value="">全部</option>@MODES@</select></label>
<label>结果 <select id="status"><option value="">全部</option><option value="pass">完成且无重叠</option>
<option value="over">完成但有重叠</option><option value="fail">未完成</option><option value="any">所有重叠</option></select></label>
<label>地图 <input id="site" placeholder="如 K209"></label><button type="reset">重置</button>
<output>@COUNT@ 次任务</output></form>
<p><small>时间相对首次进入检测区，负值代表提前。位移为进入后至恢复或结束前的最大偏移。</small></p>
<article tabindex="0" aria-label="任务明细"><table><thead><tr><th>组别</th><th>地图</th><th>方案</th><th>提案</th><th>结果</th>
<th>重叠周期</th><th>撤销 ms</th><th>回零 ms</th><th>停稳 ms</th><th>位移 mm</th></tr></thead>
<tbody>@ROWS@</tbody></table><p id="empty" hidden>没有符合条件的任务，请调整筛选。</p></article>
</main>
<script>
const rows = [...document.querySelectorAll('tbody tr')], form = document.querySelector('form');
function update(){
 const value = id => document.getElementById(id).value;
 let n=0, done=0, clean=0, sites=new Set();
 for(const r of rows){
  const d=r.dataset, s=value('status');
  r.hidden=!!((value('group') && d.group!==value('group')) || (value('mode') && d.mode!==value('mode')) ||
    (s==='any' ? d.overlap!=='1' : s && d.status!==s) || !d.site.includes(value('site').trim().toUpperCase()));
  if(!r.hidden){n++;sites.add(d.site);if(d.status!=='fail')done++;if(d.status==='pass')clean++;}
 }
 document.querySelectorAll('strong').forEach((el,i)=>el.textContent=[done,clean,n-done][i]+' / '+n);
 document.querySelector('output').textContent=sites.size+' 张图 · '+n+' 次任务';
 document.getElementById('empty').hidden=n!==0;
 document.querySelector('article').scrollTop=0;
}
form.oninput=update;form.onreset=()=>setTimeout(update,0);form.onsubmit=e=>e.preventDefault();update();
</script></html>"""


if __name__ == "__main__":
    base = Path(sys.argv[1])
    (base / "横穿复核.html").write_text(build(base), encoding="utf-8")
