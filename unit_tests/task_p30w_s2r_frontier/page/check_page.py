"""Exercise all official selections and time controls in a local headless browser."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

CHROME=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
JS="""
try{
let checked=0,pass=0,filtered=0,seeks=0,grid=0
function assertChecked(x,label){
 if(!x)throw Error(label+' '+model+' '+method+' '+(site?.id||'none'))
}
function width(){assertChecked(document.documentElement.scrollWidth<=innerWidth,'overflow')}
function change(id,value){el(id).value=value;el(id).dispatchEvent(new Event('change'))}
for(const d of Object.keys(data.models)){
 el(d).click()
 assertChecked(model===d&&el('choices').children.length===data.models[d].length,'model')
 for(const k of data.models[d]){
  el('pick-'+k).click()
  change('filter','all')
  const target=data.sites.map(s=>s.runs[d][k])
  const summary=[target.filter(r=>r.ok).length,target.filter((r,i)=>r.ok&&!data.sites[i].runs[d].base.ok).length,
                 target.filter((r,i)=>!r.ok&&data.sites[i].runs[d].base.ok).length]
  assertChecked(JSON.stringify(summary)===JSON.stringify(compare(k)),'outcomes')
  for(const o of Array.from(el('filter').options)){
   if(o.disabled)continue
   change('filter',o.value);filtered++
   const expected={all:32,bad:32-summary[0],gain:summary[1],lost:summary[2]}
   assertChecked(list.length===expected[o.value]&&el('grid').children.length===list.length,'filter count')
   assertChecked(list.every(s=>o.value==='all'||(o.value==='bad'?!s.runs[d][k].ok:outcome(s)===o.value)),'filter contents')
   el('grid').lastChild.click()
   assertChecked(site===list[list.length-1],'grid')
   el('next').click()
   assertChecked(site===list[0],'next')
   el('prev').click()
   assertChecked(site===list[list.length-1],'prev')
   grid++;width()
  }
  change('filter','all')
  for(const item of data.sites){
   change('site',item.id)
   let r=item.runs[d][k],t=data.tracks[r.trace]
   assertChecked(site===item&&method===k&&el('rows').children.length===data.models[d].length,'selection')
   assertChecked(el('map').querySelectorAll('.spot').length===4,'home + 3')
   assertChecked(el('map').querySelector('polyline').points.length===t.xy.length&&t.xy.length>1,'trace')
   assertChecked(el('stats').innerText.includes(r.home.toFixed(1)+' mm')&&el('stats').innerText.includes(r.gap.toFixed(3)+' m'),'metrics')
   assertChecked(el('stats').innerText.includes(r.ok?'返航位置误差':'中止时距起点'),'home')
   assertChecked(el('status').className===(r.ok?'ok':'bad')&&!!el('status').innerText,'reason')
   assertChecked(!/NaN|undefined/.test(el('map').innerHTML+el('stats').innerText+el('status').innerText),'text')
   assertChecked(el('time').value==t.xy.length-1,'final')
   for(const j of [0,Math.floor(t.xy.length/2)]){
    el('time').value=j
    el('time').dispatchEvent(new Event('input'))
    assertChecked(Number(el('cursor').getAttribute('cx'))===t.xy[j][0]&&el('progress').innerText.startsWith((t.ms[j]/1000).toFixed(2)),'seek')
    seeks++
   }
   el('time').value=0
   el('time').dispatchEvent(new Event('input'))
   el('seek').click();assertChecked(+el('time').value===t.nearest,'minimum')
   el('seek').click();assertChecked(+el('time').value===t.xy.length-1,'end')
   checked++;pass+=Number(r.ok);width()
  }
  for(const [n,expected] of data.models[d].entries()){
   el('rows').children[n].querySelector('button').click()
   assertChecked(method===expected,'select row')
  }
 }
}
document.body.textContent='TEST_RESULT_'+JSON.stringify({checked,pass,filtered,seeks,grid})
}catch(e){document.body.textContent='TEST_FAIL_'+String(e)}
"""

def invoke(args,*extra):
    return subprocess.run([*args,*extra],capture_output=True,check=True,timeout=80).stdout

def main(p,screens=None):
    html=p.read_text()
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as td:
        root=Path(td)
        f=root/'exercise.html'
        f.write_text(html.replace('</script>',JS+'</script>'))
        args=[str(CHROME),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
              '--no-default-browser-check','--disable-component-update','--user-data-dir='+td+'/profile']
        for dim in ('1440,1050','1024,920','768,940','390,844','320,800'):
            size='--window-size='+dim
            raw=invoke(args,size,'--dump-dom',f.as_uri()).decode()
            if '<body>TEST_RESULT_' not in raw:
                raise ValueError(raw[-260:])
            result=json.loads(raw.split('TEST_RESULT_')[-1].split('<')[0])
            if result['checked']!=192 or result['seeks']!=384 or result['pass']!=174 or result['filtered']!=14:raise ValueError(result)
            print(dim,result,'no horizontal overflow',flush=True)
            if screens and dim in ('1440,1050','390,844'):
                invoke(args,size,'--screenshot='+str(screens/(dim.split(',')[0]+'.png')),p.as_uri())

if __name__=='__main__':
    main(*(Path(a).resolve() for a in sys.argv[1:]))
