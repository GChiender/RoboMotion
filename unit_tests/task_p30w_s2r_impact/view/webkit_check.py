"""Native GTK offscreen. No browser navigation or network adapters."""
import sys,hashlib,json,gi
from pathlib import Path
gi.require_version('Gtk','3.0')
gi.require_version('WebKit2','4.0')
from gi.repository import Gtk,WebKit2,GLib
from s2r_impact import view

root = Path(sys.argv[1])
html=view.render(root)
assert html==view.render(root) and 'https:' not in html and 'http:' not in html
print('deterministic',len(html.encode()),hashlib.sha256(html.encode()).hexdigest(),flush=True)
width=int(sys.argv[2])
w=Gtk.OffscreenWindow()
w.set_default_size(width,1150)
browser=WebKit2.WebView.new_with_context(WebKit2.WebContext.new_ephemeral())
w.add(browser)
passed=False
body=r"""
(()=>{
try{
 const check=(ok,what)=>{if(!ok)throw Error(what)};
 check(runs.length===256,'count');
 const pick=(d,v)=>{id(d).value=v;id(d).dispatchEvent(new Event('change'))};
 const visible=[...id('site').options].map(x=>x.value);
 check(visible.length===8,'sites');
 let cases=0, jumps=0;
 for(const r of runs){
   for(const d of dims) if(id(d).value!==r[d])pick(d,r[d]);
   check(r===selected,'selection '+r.site+r.kind+r.physics+r.arm);
   check(document.querySelectorAll('#compare tr.active').length===1,'active');
   check(id('plot').querySelectorAll('path').length===4,'curves');
   check(id('metrics').innerText.includes(F(r.overlap_ms)),'overlap');
   check(id('metrics').innerText.includes(F(r.gap_mm)),'gap');
   check((id('badge').innerText==='综合通过')===!!r.clean,'clean');
   for(const b of id('jumps').children){b.click();jumps++}
   id('bar').value=8;id('bar').dispatchEvent(new Event('input'));
   id('next').click();check(current===9,'next');id('back').click();check(current===8,'back');
   check(id('clock').textContent===(r.start_ms+160)+' ms','time');
   cases++;
 }
 id('risk').click();check(bad(selected),'risk');
 id('falseStop').click();check(selected.empty_stop,'false stop');
 id('fine').click();check(selected.overlap_ms!==selected.coarse_ms,'coarse comparison');
 choose(runs.find(bad));
 const rowCount=id('compare').children.length;
 id('compare').querySelectorAll('button')[rowCount-1].click();
 check(id('compare').lastChild.className==='active','compare');
 choose(runs.find(bad));
 check(document.documentElement.scrollWidth<=window.innerWidth+1,'horizontal overflow '+document.documentElement.scrollWidth);
 return JSON.stringify({ok:true,cases,jumps,width:innerWidth,summary:id('total').innerText,flags:id('summary').innerText,selectedCase:id('title').innerText});
}catch(e){return JSON.stringify({ok:false,why:String(e),stack:e.stack})}
})()
"""
def done(obj,res,data):
    global passed
    try:
        text=obj.evaluate_javascript_finish(res).to_string()
        print(text,flush=True)
        passed=json.loads(text)['ok']
        if passed:
            GLib.timeout_add(200,capture)
            return
    finally:
        if not passed: Gtk.main_quit()

def capture():
    if len(sys.argv)>3:
        w.get_pixbuf().savev(sys.argv[3], 'png', [], [])
    Gtk.main_quit()
    return False

def loaded(obj,event):
    if event==WebKit2.LoadEvent.FINISHED:
        obj.evaluate_javascript(body,-1,None,None,None,done,None)

browser.connect('load-changed',loaded)
w.show_all()
GLib.timeout_add_seconds(45, Gtk.main_quit)
browser.load_html(html,None)
Gtk.main()
sys.exit(0 if passed else 1)
