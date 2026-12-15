"""Verify the self-contained local report in Chromium, including each route interaction."""
import sys,subprocess,tempfile
from pathlib import Path
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
p=Path(__file__).with_name('巡检复核.html')
test="""
let checked=0;
for(const id of ids){
 site.value=id
 for(const m of ['hybrid','gpt']){
  mode.value=m;mode.onchange()
  if(!el('drawing').querySelector('polyline')||el('park').rows.length!==8)throw Error('coverage')
  for(let i=0;i<step.length;i++){
   step.selectedIndex=i;step.onchange()
   let body=el('events').innerText
   if(body.includes('undefined')||body.includes('NaN')||el('events').rows.length!==6||!body.includes('当前到位证明'))throw Error('steps')
   checked++
  }
 }
}
el('advance').click()
if(step.selectedIndex!==0)throw Error('next action')
el('next').click()
if(site.selectedIndex!==0)throw Error('next site')
document.body.textContent='all-maps-verified-'+checked+'-layout-'+(document.documentElement.scrollWidth<=innerWidth?'ok':'overflow')
"""
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    copy=work/'verify.html'
    copy.write_text(p.read_text().replace('</script>',test+'</script>'))
    command=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
        '--no-default-browser-check','--disable-component-update','--user-data-dir='+str(work/'profile')]
    for wh in ('1300,1100','390,844'):
        html=subprocess.run([*command,'--window-size='+wh,'--dump-dom',copy.as_uri()],capture_output=True,timeout=50,check=True).stdout
        if b'all-maps-verified-2696-layout-ok' not in html:
            raise ValueError(html[-180:])
        print(wh,'60 maps, 2696 actions OK')
    if len(sys.argv)>1:
        subprocess.run([*command,'--window-size=1230,1100','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=30,check=True)
