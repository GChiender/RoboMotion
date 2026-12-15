"""Check the offline dashboard using the locally installed headless Chromium."""
from pathlib import Path
import tempfile,sys,subprocess
p=Path(__file__).with_name('跨步对照.html')
chrome=Path.home()/'.cache/ms-playwright/chromium-1255/chrome-linux64/chrome'
test="""


let seen=0,ok=[0,0,0],flow=true
for(const [k,n] of [['err',10],['diff',6],['new',24],['all',124]]){
 document.querySelector('[data-p="'+k+'"]').click()
 if(el('pick').options.length!==n)throw Error(k+' '+el('pick').options.length)
}
for(const scene of all){
 el('pick').value=scene.id;select()
 seen++;A.forEach((a,i)=>ok[i]+=a.ok)
 if(!el('heading').textContent.includes(scene.label)||el('steps').children.length!==scene.tasks)throw Error(scene.id)
 if(scene.id==='P129'&&!el('alerts').innerText.includes('50.278'))throw Error('veto')
 if(scene.id==='P33'&&!el('alerts').innerText.includes('50.011'))throw Error('wrong veto')
 for(let t=0;t<scene.tasks;t++){
  el('steps').children[t].click()
  if(+el('step').value!==t+1||/undefined|NaN/.test(el('map').innerHTML+el('values').innerText))throw Error('step')
 }
 flow=flow&&document.documentElement.scrollWidth<=innerWidth
}
document.body.textContent='tested-'+[seen,...ok,flow].join('-')
"""
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'test.html'
    f.write_text(p.read_text().replace('</script>',test+'</script>'))
    args=[str(chrome),'--headless','--disable-gpu','--no-first-run','--disable-background-networking',
          '--no-default-browser-check','--disable-component-update','--user-data-dir='+d+'/profile']
    for dim in ('1440,1100','1120,920','390,844'):
        html=subprocess.run([*args,'--window-size='+dim,'--dump-dom',f.as_uri()],capture_output=True,check=True,timeout=60).stdout
        if b'tested-124-117-118-118-true' not in html:raise ValueError(html[-260:])
        print(dim,'124 layouts, 117/118/118 complete, all filters. No horizontal overflow.')
    if len(sys.argv)>1:
        subprocess.run([*args,'--window-size=1440,1080','--screenshot='+sys.argv[1],p.as_uri()],capture_output=True,timeout=35,check=True)
