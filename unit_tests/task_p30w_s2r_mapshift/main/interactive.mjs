/** Verify local interaction and every geometric case without network or GPU. */
import assert from 'node:assert/strict'
import {createRequire} from 'node:module'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {mkdirSync} from 'node:fs'
import {resolve,join} from 'node:path'
const require=createRequire(import.meta.url)
const home=process.env.HOME
const {chromium}=require(process.env.PLAYWRIGHT_CORE??require.resolve('playwright-core',{
 paths:[fileURLToPath(new URL('../../../Tools/robodog_lab/web',import.meta.url)),
        home+'/Workspace/RoboDog/Tools/robodog_lab/web',
        home+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node']
}))
const [html,out]=process.argv.slice(2)
assert.ok(html&&out,'node interactive.mjs /abs/动态复核.html /abs/screens')
mkdirSync(out,{recursive:true})
const href=pathToFileURL(resolve(html)).href
const browser=await chromium.launch({
 executablePath:process.env.ROBODOG_CHROMIUM??home+'/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
 args:['--disable-gpu','--disable-background-networking','--disable-dev-shm-usage','--disable-extensions']
})
try{
 for(const width of [1280,390]){
  const page=await browser.newPage({offline:true,viewport:{width,height:980}})
  let errors=[];page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{if(r.url()!==href)errors.push(r.url())})
  await page.goto(href)
  await page.screenshot({path:join(out,width+'.png'),fullPage:true})
  let tests=await page.evaluate(()=>{
   let n=0
   for(const option of [...el('site').options]){
     el('site').value=option.value;el('site').dispatchEvent(new Event('change'))
     for(const b of el('modes').children){
       b.click();let r=at()
       if(!el('lead').innerText.includes(status[r.outcome])||!el('title').innerText.includes(r.site)||
         !el('map').querySelector('polyline')||document.documentElement.scrollWidth>innerWidth)throw Error('render '+r.site+' '+mode)
       el('start').click();if(el('at').textContent!='0.00 s')throw Error('start')
       for(const btn of el('jump').children){
        btn.click()
        if(+el('at').textContent.split(' ')[0]*1000<+btn.dataset.key-.1)throw Error('jump '+r.site+mode+btn.innerText+btn.dataset.key+el('at').textContent)
        if(btn.innerText==='制动'&&!el('note').innerText.includes('已请求'))throw Error('brake')
       }
       el('end').click();if(parseFloat(el('at').textContent)!==+r.elapsed_ms/1000)throw Error('end')
       n++
     }
   }return n
  })
  assert.equal(tests,240);assert.deepEqual(errors,[])
  console.log(width,tests,'ok');await page.close()
 }
}finally{await browser.close()}
