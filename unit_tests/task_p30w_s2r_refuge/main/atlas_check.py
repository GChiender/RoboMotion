"""WebKitGTK ephemeral offline rendering and interaction tests."""
import json,sys,gi,hashlib
from pathlib import Path
gi.require_version('Gtk','3.0')
gi.require_version('WebKit2','4.0')
from gi.repository import Gtk,WebKit2,GLib

folder=Path(sys.argv[1]);width=int(sys.argv[2])
page=folder.read_text()
assert page==folder.read_text() and 'http:' not in page and 'https:' not in page and len(page.encode())<12_000_000
print(len(page.encode()),hashlib.sha256(page.encode()).hexdigest(),flush=True)
win=Gtk.OffscreenWindow()
win.set_default_size(width,1170)
view=WebKit2.WebView.new_with_context(WebKit2.WebContext.new_ephemeral());win.add(view)
code=r"""
(()=>{
 try{
 function ok(v,k){if(!v)throw Error(k)}
 let total=0;
 ok(maps.length===256,'count')
 for(let i=0;i<maps.length;i++){
  select(i);ok(m.id===maps[i].id&&m.track.length>2,'track')
  ok($('pics').children.length===3,'photos')
  for(const b of $('pics').children){b.click();ok(+$('seek').value>0,'photo timing')}
  ok(document.documentElement.scrollWidth<=innerWidth+1,'wide '+i)
  total++
 }
 for(const [key,n] of [['joint',32],['open',16],['closed',16],['diff',2]]){
  $('filter').value=key;filter();ok(list.length===n,key)
 }
 ok(m.id==='R519','diff');$('next').click();ok(m.id==='R528','second');$('reset').click()
 $('term').value='____';filter();ok($('content').hidden&&!$('empty').hidden,'empty')
 $('term').value='R519';filter();ok(list.length===1&&m.physics===false,'search')
 $('reset').click();select(maps.findIndex(v=>v.id==='R519'))
 ok($('more').getAttribute('href')==='人行通道复盘.html','link')
 window.scrollTo(0,0)
 return JSON.stringify({ok:true,total,dim:innerWidth})
 }catch(e){return JSON.stringify({ok:false,message:String(e),stack:e.stack})}
})()"""
passed=False
def capture():
    win.get_pixbuf().savev(sys.argv[3],'png',[],[])
    Gtk.main_quit()
    return False
def done(obj,res,data):
    global passed
    js=obj.evaluate_javascript_finish(res).to_string()
    print(js,flush=True)
    passed=json.loads(js)['ok']
    if passed:GLib.timeout_add(300,capture)
    else:Gtk.main_quit()
def loaded(obj,event):
    if event==WebKit2.LoadEvent.FINISHED:obj.evaluate_javascript(code,-1,None,None,None,done,None)
view.connect('load-changed',loaded)
win.show_all()
GLib.timeout_add_seconds(60,Gtk.main_quit)
view.load_html(page,None)
Gtk.main()
sys.exit(0 if passed else 1)
