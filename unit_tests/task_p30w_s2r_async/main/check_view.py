"""Check the local chart and all selection changes in Chromium without a server."""
import sys,subprocess,tempfile
from pathlib import Path
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
p=Path(__file__).with_name('巡检复验.html')
test="""
if(!el('state').innerText.includes('第 12 步')||!el('note').textContent.includes('0.050019'))throw Error('P71')
if(!el('new').innerText.includes('3/8')||!el('new').innerText.includes('5/8'))throw Error('downhill')
let ok=0,over=0,end=0,arms=0
for(const q of ['sr9','fit1']){
 el('plant').value=q;el('plant').onchange()
 for(const b of [...el('map').children]){
    b.click()
    const title=el('state').textContent
    if(!title.startsWith(b.textContent)||/NaN|undefined/.test(el('note').innerText))throw Error('case')
    if(title.includes('通过'))ok++
    if(title.includes('超限'))over++
    if(title.includes('用尽'))end++
 }
 el('model').value=q;el('model').onchange()
 for(const o of el('surface').options){
    el('surface').value=o.value;el('surface').onchange()
    for(let i of [0,80,300]){
       el('scrub').value=i;el('scrub').oninput()
       if(el('plot').querySelectorAll('polyline').length!==3||/undefined|NaN/.test(el('plot').innerHTML+el('keys').innerHTML))throw Error('axis')
       if(!el('clock').textContent.includes((i/10).toFixed(1)))throw Error('time')
    }
    arms++
 }
}
document.body.textContent='tested-'+[ok,over,end,arms,document.documentElement.scrollWidth<=innerWidth].join('-')
"""
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    copy=work/'verify.html'
    copy.write_text(p.read_text().replace('</script>',test+'</script>'))
    command=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
             '--no-default-browser-check','--disable-component-update','--user-data-dir='+str(work/'profile')]
    for wh in ('1300,1100','390,844'):
        html=subprocess.run([*command,'--window-size='+wh,'--dump-dom',copy.as_uri()],capture_output=True,timeout=60,check=True).stdout
        if b'tested-117-1-2-10-true' not in html:raise ValueError(html[-240:])
        print(wh,'117 passed, 1 outlier, 2 end-of-input, 10 grade/model combinations OK')
    if len(sys.argv)>1:
        subprocess.run([*command,'--window-size=1230,1220','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=35,check=True)
