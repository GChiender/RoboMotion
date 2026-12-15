"""Offline browser acceptance in an ephemeral WebKitGTK view."""
from pathlib import Path
import gi,json,sys
gi.require_version('Gtk','3.0')
gi.require_version('WebKit2','4.0')
from gi.repository import Gtk,WebKit2,GLib
page,width,shot=sys.argv[1:4]
width=int(width)
content=Path(page).read_text()
assert 'https:' not in content and 'http:' not in content
win=Gtk.OffscreenWindow()
win.set_default_size(width,1240)
view=WebKit2.WebView.new_with_context(WebKit2.WebContext.new_ephemeral())
win.add(view)
passed=False
run=r"""
(()=>{
 try{
  function ok(b,msg){if(!b)throw Error(msg)}
  function check(){ok(document.documentElement.scrollWidth<=innerWidth+1,'overflow '+document.documentElement.scrollWidth)}
  function choose(id,v){$(id).value=v;$(id).dispatchEvent(new Event('change'))}
  function button(key){document.querySelector(key).click()}
  const el=$('stops')
  ok(el.children.length===2&&el.innerText.includes('缺窗'),'D1')
  ok($('stats').children[0].innerText.includes('0.0116'),'opening')
  check()
  let n=0,a=0,skipped=0,count=0
  for (let s of keys(series)){
   choose('series',s)
   for(let b of keys(methods)){
    choose('branch',b)
    for(let k of keys(spans)){
     button('#windows [data-win="'+k+'"]')
     const target=data[s][b].win[k]
     ok($('axes').children.length===16&&$('gyro').children.length===3,'tile count')
     Array.from(document.querySelectorAll('.tile strong')).forEach((node,i)=>{
       ok(node.textContent==fmt(Object.values(target.axes)[i].rmse),'axis')
       a++
     })
     ok($('period').innerText.includes(target.samples+' 帧'),'time')
     n++
    }
    for(let k of keys(phases)){
     choose('phase',k)
     const ev=data[s][b].events
     keys(ev).forEach((e,i)=>{
      let stop=ev[e][k],node=el.children[i]
      if(stop.status=='ok'){
       ok(node.innerText.includes(signed(stop.yaw_error,3)+'°'),'yaw '+s)
      }else{
       ok(node.innerText.includes('缺窗')&&!node.querySelector('.kv'),'missing')
       if(k=='settle')skipped++
      }
      count++
     })
    }
    check()
   }
  }
  ok(n===330&&a===6270&&count===616&&skipped===22,'inventory')
  choose('series','CL2'); choose('branch','sr9')
  button('#windows [data-win="opening"]');button('.tile[data-idx="0"]')
  ok($('detail').innerText.includes('FL_hip_joint'),'axis')
  button('#detail [data-win="total"]');ok(win==='total','window')
  for(let k=0;k<19;k++){
    button('.tile[data-idx="'+k+'"]')
    ok(idx===k && $('selected').innerText.startsWith(names[k]),'tap')
    check()
  }
  $('worst').click()
  ok(idx<19,'worst')
  let details=$('evidence')
  $('compareBox').open=true
  for(let b of keys(methods)){
    button('button[data-plan="'+b+'"]')
    ok($('branch').value===b && $('comparison').children.length==12,'plan')
    check()
  }
  $('compareBox').open=false
  details.open=true;check();details.open=false
  choose('series','D2');choose('phase','settle');ok(el.innerText.includes('缺窗')&&el.innerText.includes('D2R'),'D2')
  choose('series','D1');choose('branch','rolling')
  button('#windows [data-win="opening"]');button('.tile[data-idx="1"]');check()
  window.scrollTo(0,0)
  if(showTable){$('compareBox').open=true;$('compareBox').scrollIntoView();check()}
  return JSON.stringify({ok:true,width:innerWidth,n,axes:a,stops:count,missing:skipped,height:document.documentElement.scrollHeight})
 }catch(e){return JSON.stringify({ok:false,message:String(e),stack:e.stack})}
})()"""
run=run.replace('showTable','true' if len(sys.argv)>4 else 'false')
def capture():
    win.get_pixbuf().savev(shot,'png',[],[])
    Gtk.main_quit()
    return False

def done(obj,res,data):
    global passed
    js=obj.evaluate_javascript_finish(res).to_string()
    print(js,flush=True)
    result=json.loads(js)
    passed=result['ok'] and result['width']==width
    if passed:GLib.timeout_add(350,capture)
    else:Gtk.main_quit()

def loaded(obj,event):
    if event==WebKit2.LoadEvent.FINISHED:obj.evaluate_javascript(run,-1,None,None,None,done,None)

view.connect('load-changed',loaded)
win.show_all()
GLib.timeout_add_seconds(80,Gtk.main_quit)
view.load_html(content,None)
Gtk.main()
sys.exit(0 if passed else 1)
