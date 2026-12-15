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
assert.ok(html&&out,'node interactive.mjs /abs/横移相位.html /abs/screens')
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
    let total=0
    for(let i=0;i<68;i++){
      pick('site',i)
      for(let j=0;j<one('arm').options.length;j++){
        pick('arm',j)
        if(!one('result').textContent.includes('符合预期')||one('decision').textContent.includes('undefined'))throw Error('result '+[i,j])
        for(let k of [0,55,100]){
          one('seek').value=k;one('seek').dispatchEvent(new Event('input'))
          if(/undefined|NaN/.test(one('route').innerHTML)||one('route').querySelectorAll('circle').length!==4)throw Error('route')
        }
        total++
      }
    }
    for(let i=0;i<4;i++)for(let j=0;j<6;j++){
      pick('clip',i);pick('model',j)
      if(/undefined|NaN/.test(one('curve').innerHTML)||one('curve').querySelectorAll('polyline').length!==2)throw Error('gait')
    }
    return total
  })
  assert.equal(count,272)
  assert.deepEqual(errors,[])
  console.log(width,count,24)
  await page.close()
 }
}finally{await browser.close()}
