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
 let total=0,denied=0,jumps=0,shots=0,partial=0,rows=0
 const small=maps.length===1
 ok((small&&all.length===16)||(!small&&maps.length===32&&all.length===400),'set')
 for(let j=0;j<maps.length;j++){
    $('site').value=j
    $('site').dispatchEvent(new Event('change'))
    if(!small){
        $('pair').click();ok(scene===maps[(j+16)%32],'paired')
        $('pair').click()
    }
    const seen=new Set()
    for(const dir of ['plus','minus']){
        $(dir).click()
        ok($(dir).getAttribute('aria-pressed')==='true','direction')
        const choices=Array.from(document.querySelectorAll('.trial'),b=>b.dataset.key)
        ok(choices.length===10&&new Set(choices).size===10,'choices')
        for(const key of choices){
            if(seen.has(key))continue
            seen.add(key)
            document.querySelector('[data-key="'+key+'"]').click()
            const active=document.querySelectorAll('.trial[aria-pressed="true"]')
            ok(active.length===1&&which===key&&direction===dir&&scene===maps[j],'active')
            ok(document.documentElement.scrollWidth<=innerWidth+1,'overflow '+which)
            if(!run){
                ok(!$('no_route').hidden&&$('detail').hidden&&$('camera').hidden&&which.startsWith('avoid_'),'denial')
                denied++
                continue
            }
            ok(run===scene.runs[key]&&$('no_route').hidden&&!$('detail').hidden,'detail')
            ok(samples.length===700&&path.length>=2,'plots')
            ok(document.querySelectorAll('.track').length===8,'rows')
            for(const b of $('jumps').children)if(!b.disabled){b.click();jumps++}
            ok(!$('camera').hidden,'camera')
            if(run.shot){
                $('locate').click()
                ok(index===Math.round(run.shot[0]/20),'location')
                ok(cameraId===run.shot[1]&&frameId*100-4*cameraId===run.shot[0],'frame position')
                function count(id){
                    let c=0
                    const px=$(id).getContext('2d').getImageData(0,0,96,54).data
                    for(let i=0;i<px.length;i+=4)if(px[i]===214&&px[i+1]===48&&px[i+2]===30)c++
                    return c
                }
                ok(count('prior')===run.shot[2]&&count('after')===run.shot[3],'pixel counts')
                if(run.shot[2]>run.shot[3]&&run.shot[3])partial++
                shots++
            }else ok($('locate').disabled,'no shot')
            $('rear').click();go(590);ok(cameraId===1&&frameId===6,'rear sample')
            go(580);ok(frameId===5,'earlier sample')
            $('front').click();ok(cameraId===0&&frameId===5,'front sample')
            $('prevFrame').click();ok(frameId===4&&index===20,'previous camera')
            $('nextFrame').click();ok(frameId===5&&index===25,'next camera')
            frameJump(140,1);ok(frameId===140&&index===699,'final camera')
            if(run.stable_margin_ms!=null)ok(active[0].innerText.includes(times(run.stable_margin_ms)),'margin')
            go(0)
            $('next').click();ok(index===1,'next')
            $('prev').click();ok(index===0,'previous')
            $('seek').value=$('seek').max
            $('seek').dispatchEvent(new Event('input'))
            ok(index===699&&$('next').disabled,'last')
            total++
        }
    }
    ok(seen.size===16,'covered')
    rows+=seen.size
 }
 ok(total===all.length&&denied===blocked&&rows===maps.length*16,'incomplete')
 $('find').click()
 ok(run.shot[2]>run.shot[3]&&run.shot[3]>0,'partial')
 $('site').value=0
 $('site').dispatchEvent(new Event('change'))
 $('minus').click()
 document.querySelector('[data-key="avoid_minusslow"]').click()
 $('play').click();ok(timer,'play')
 $('play').click();ok(!timer,'pause')
 ok(canvas.getContext('2d').getImageData(550,475,1,1).data[3]>0,'paint')
 window.scrollTo(0,0)
 return JSON.stringify({ok:true,total,denied,jumps,shots,partial,dim:innerWidth})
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
GLib.timeout_add_seconds(120,Gtk.main_quit)
view.load_html(page,None)
Gtk.main()
sys.exit(0 if passed else 1)
