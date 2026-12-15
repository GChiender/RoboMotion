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
assert.ok(html&&out,'node interactive.mjs /abs/坡度与遮挡.html /abs/screens')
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
  const count=await page.evaluate(()=>{
    const one=id=>document.getElementById(id),pick=(id,i)=>{one(id).selectedIndex=i;one(id).dispatchEvent(new Event('input'))}
    if(document.body.scrollWidth>innerWidth)throw Error('overflow')
    let a=0,b=0
    for(let i=0;i<34;i++)for(let k=0;k<5;k++){
      pick('site',i);pick('mode',k)
      for(let m of [0,10,90]){
        one('seek').value=m;one('seek').dispatchEvent(new Event('input'))
        if(one('chart').querySelectorAll('polyline').length!==2||/undefined|NaN/.test(one('chart').innerHTML+one('readout').textContent))throw Error('invalid')
      }
      if(one('checks').querySelectorAll('img').length!==3||!one('map').querySelector('polyline')||/NaN|undefined/.test(one('map').innerHTML))throw Error('map')
      a++
    }
    for(let g=0;g<7;g++)for(let c=0;c<6;c++)for(let f=0;f<5;f++)for(let l=0;l<4;l++){
      pick('group',g);pick('model',c);pick('field',f);pick('lag',l)
      if(one('body').children.length!==4||/undefined|NaN/.test(one('body').innerHTML))throw Error('table')
      b++
    }
    for(let i=0;i<5;i++){
      pick('pulse',i)
      if(one('swap').children.length!==(i===0?1:3)||/undefined|NaN/.test(one('swap').innerHTML))throw Error('B')
    }
    return [a,b]
  })
  assert.deepEqual(count,[170,840])
  assert.deepEqual(errors,[])
  console.log(width,...count)
  await page.close()
 }
}finally{await browser.close()}
