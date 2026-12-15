"""Check the offline dashboard using the locally installed headless Chromium."""
from pathlib import Path
import tempfile,sys,subprocess
p=Path(__file__).with_name('巡检对照.html')
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
test="""
let n=0,count=0,flow=true
$('changed').click()
if(choices.join()!=='P04,P11,P46,P69,P111,P117,P119')throw Error('filter')
if(Object.keys(maps).length!==168||Object.keys(traces).length!==443)throw Error('count')
for(const g in labels){
 $('tab'+g).click()
 if($('changed').disabled!==(g!=='P')||choices.length!==Object.keys(sets[g]).length)throw Error('tab')
 for(const s of choices)for(const v in sets[g][s]){
  choose(s,v);n++;count+=Number(rec.ok)
  if($('line').points.length!==track.length||!$('notes').innerText.includes(names[v])||!$('methods').innerText.includes(names[v])||$('progress').innerText!==rec.a.length+' / '+rec.q)throw Error('data')
  flow=flow&&document.documentElement.scrollWidth<=innerWidth
 }
 $('play').click();$('play').click()
 if(timer||+$('time').value!==0||$('line').points.length!==1)throw Error('play')
 $('time').value=3;$('time').oninput({target:$('time')})
 if($('line').points.length!==4)throw Error('seek')
}
document.body.textContent='checked-'+[n,count,flow].join('-')
"""
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'test.html'
    f.write_text(p.read_text().replace('</script>',test+'</script>'))
    args=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
          '--no-default-browser-check','--disable-component-update','--user-data-dir='+d+'/profile']
    for dim in ('1440,1100','1120,920','768,920','390,844','320,760'):
        html=subprocess.run([*args,'--window-size='+dim,'--dump-dom',f.as_uri()],capture_output=True,check=True,timeout=60).stdout
        if b'checked-849-837-true' not in html:raise ValueError(html[-260:])
        print(dim,'168 layouts, 849 selections, 837 completions, all filters. No horizontal overflow.')
    if len(sys.argv)>1:
        subprocess.run([*args,'--window-size=1440,1080','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=35,check=True)
