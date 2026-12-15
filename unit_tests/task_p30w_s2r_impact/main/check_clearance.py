"""Native GTK offscreen. No browser navigation or network adapters."""
import sys,hashlib,json,gi
from pathlib import Path
gi.require_version('Gtk','3.0')
gi.require_version('WebKit2','4.0')
from gi.repository import Gtk,WebKit2,GLib
html=Path(sys.argv[1]).read_text()
width=int(sys.argv[2])
w=Gtk.OffscreenWindow()
w.set_default_size(width,1150)
browser=WebKit2.WebView.new_with_context(WebKit2.WebContext.new_ephemeral())
w.add(browser)
passed=False
body=r"""
(()=>{
try{
 if(rows.length!==160||buttons.length!==160||document.body.scrollWidth>innerWidth)throw Error('count/width')
 for(let i=0;i<160;i++){
    buttons[i].click();
    const [site,arm,lead,g,t,x,y,u,v]=rows[i];
    if(active!==i || document.querySelectorAll('[aria-pressed=true]').length!==1||
         !id('value').innerText.includes(Math.abs(g).toFixed(2))||
         Math.abs(+id('disc').getAttribute('cy')+y)>1e-6||
         Math.abs(+id('point').getAttribute('cx')-u)>1e-6||
         !id('detail').innerText.includes(String(t)+' ms'))throw Error('failed '+i)
 }
 choose(110);
 return JSON.stringify({ok:true,n:rows.length,width:innerWidth,case:id('title').innerText,gap:id('value').innerText})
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
