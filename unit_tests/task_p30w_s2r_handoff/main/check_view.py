"""Check the local chart and all selection changes in Chromium without a server."""
import sys,subprocess,tempfile
from pathlib import Path
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
p=Path(__file__).with_name('巡检复验.html')
test="""
if(!el('note').innerText.includes('4.719')||!el('status').innerText.includes('未通过'))throw Error('default')
let hist=0,yes=0,loss=0,no=0
for(const b of el('cases').children){
 b.click()
 if(el('title').innerText.indexOf(b.textContent)!==0)throw Error('site')
 if(!track){if(!el('time').hidden)throw Error('hist');hist++}
}
for(const b of el('presets').children)b.click()
for(const q of runs){
 jump(q.site,q.surface,q.model,q.rule,q.case)
 if(track!==q||el('time').hidden)throw Error('case')
 if(+q.strict)yes++
 else if(+q.loss_ok)loss++
 else no++
 if(!el('progress').textContent.includes('已签收 '+q.points+' 站'))throw Error('station')
 el('snap').click()
 el('scrub').value=0;draw()
 if(!el('clock').innerText.startsWith('0.0')||/undefined|NaN/.test(el('grid').innerText+el('map').innerHTML))throw Error('zero')
}
for(const b of [...el('options').children])b.click()
const flow=document.documentElement.scrollWidth<=innerWidth
document.body.textContent='tested-'+[hist,yes,loss,no,flow].join('-')
"""
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    copy=work/'verify.html'
    copy.write_text(p.read_text().replace('</script>',test+'</script>'))
    command=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
             '--no-default-browser-check','--disable-component-update','--user-data-dir='+str(work/'profile')]
    for wh in ('1300,1100','390,844'):
        html=subprocess.run([*command,'--window-size='+wh,'--dump-dom',copy.as_uri()],capture_output=True,timeout=60,check=True).stdout
        if b'tested-60-189-22-17-true' not in html:raise ValueError(html[-240:])
        print(wh,'60 prior plans, 189 returns, 22 loss tests, 17 rejected or incomplete')
    if len(sys.argv)>1:
        subprocess.run([*command,'--window-size=1200,1160','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=35,check=True)
