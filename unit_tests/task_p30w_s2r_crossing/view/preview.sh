#!/bin/bash
set -eu
t=unit_tests/task_p30w_s2r_crossing/view
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" - "$t" <<'PY'
from s2r_crossing.view import *
d=Path(sys.argv[1]);(d/'preview.html').write_text(render(read(d/'preview.json')).replace('32 张地图','试查两图'))
PY
node - "$t" <<'JS'
const {chromium}=require('$HOME/Workspace/RoboDog/Tools/robodog_lab/web/node_modules/playwright-core')
const {pathToFileURL}=require('node:url')
;(async()=>{
 const b=await chromium.launch({headless:true,args:['--disable-background-networking']})
 for(const width of [1440,390]){
  const page=await b.newPage({viewport:{width,height:900},offline:true})
  page.on('pageerror',console.error)
  await page.goto(pathToFileURL(process.argv[2]+'/preview.html').href)
  await page.screenshot({path:process.argv[2]+'/'+width+'p.png',fullPage:true})
 }
 await b.close()
})()
JS
