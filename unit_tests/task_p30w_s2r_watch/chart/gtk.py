"""WebKitGTK ephemeral offline rendering and interaction tests."""
import json,sys,gi,hashlib
from pathlib import Path
gi.require_version('Gtk','3.0')
gi.require_version('WebKit2','4.0')
from gi.repository import Gtk,WebKit2,GLib
from s2r_watch import chart as board
folder=Path(sys.argv[1]);width=int(sys.argv[2])
page=board.render(folder)
assert page==board.render(folder) and 'http:' not in page and 'https:' not in page and len(page.encode())<12_000_000
print(len(page.encode()),hashlib.sha256(page.encode()).hexdigest(),flush=True)
win=Gtk.OffscreenWindow()
win.set_default_size(width,1170)
view=WebKit2.WebView.new_with_context(WebKit2.WebContext.new_ephemeral());win.add(view)
code=r"""
(()=>{
 try{
 function ok(v,k){if(!v)throw Error(k)}

 ok(selected.site==='N415'&&selected.kind==='late','default')
 let n=0,jumps=0,narrow=0;
 for(const b of $('grid').querySelectorAll('button')){
  b.click();ok(selected===pairs[n++],'select');
  for(const j of $('jumps').children){j.click();jumps++}
  $('slider').value=8;$('slider').dispatchEvent(new Event("input"));
  $('next').click();ok(idx===9,'next');$('prev').click();ok(idx===8,'prev');
  go(limit);if(selected.old.truncated){ok($('old').textContent==='此处无记录','clipped');narrow++}
  ok(document.querySelectorAll('.bar').length===8,'bands');
 }
 for(const j of $('picks').children)j.click();
 choose(12);
 ok($('joint').textContent.includes('27/72')&&$('joint').textContent.includes('11/56'),'joint');
 ok(n===72&&narrow===1&&document.documentElement.scrollWidth<=innerWidth+1,'counts/overflow');
 return JSON.stringify({ok:true,n,jumps,narrow,summary:$('joint').textContent,dim:innerWidth});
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
