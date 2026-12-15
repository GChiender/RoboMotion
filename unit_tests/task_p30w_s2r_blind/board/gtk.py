"""WebKitGTK ephemeral offline rendering and interaction tests."""
import json,sys,gi,hashlib
from pathlib import Path
gi.require_version('Gtk','3.0')
gi.require_version('WebKit2','4.0')
from gi.repository import Gtk,WebKit2,GLib
from s2r_blind import board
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
 function set(k,v){$(k).value=v;$(k).dispatchEvent(new Event("change"))}
 ok(chosen[0].site==='N415'&&chosen[0].kind==='early'&&chosen[0].x===1.2,'default');
 let n=0,jumps=0,narrow=0;
 for(const pair of pairs){
   const a=pair[0];
   set("site",a.site);set("home",a.x);set("kind",a.kind);
   ok(chosen===pair,'selection '+a.site+' '+a.x+' '+a.kind);
   for(const b of $('jumps').children){if(!b.disabled){b.click();jumps++}}
   $('slider').value=8;$('slider').dispatchEvent(new Event("input"));
   $('next').click();ok(idx===9,'next');$('prev').click();ok(idx===8&&$('clock').textContent==='160 ms','prev');
   ok(document.querySelectorAll('svg').length===2,'maps');
   ok(document.querySelectorAll('.band').length===8,'lanes');
   ok($('metrics').children.length>=12,'table');
   go(limit);for(let i=0;i<2;i++)if(chosen[i].z.length<=limit){ok(!$('frame'+i).children.length,'short');narrow++}
   n++
 }
 $('play').click();ok(!!timer,'play');$('play').click();ok(!timer,'pause');
 if(!$('timeout').disabled){$('timeout').click();ok(chosen.some(r=>r.reason.endsWith('timeout')),'timeout')}
 $('conflict').click();ok(chosen.some(r=>r.gap_mm!=null&&r.gap_mm<=0),'conflict');
 $('reset').click();ok(document.documentElement.scrollWidth<=innerWidth+1,'overflow');
 return JSON.stringify({ok:true,n,jumps,narrow,summary:$('summary').innerText,dim:innerWidth});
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
