import fs from 'node:fs/promises';
import path from 'node:path';
import {Workbook, SpreadsheetFile} from '@oai/artifact-tool';

const [src,output] = process.argv.slice(2)
const results=JSON.parse(await fs.readFile(path.join(src,'run/results.json'),'utf8'))
const trials=results.sort((a,b)=>Math.abs(a.w)-Math.abs(b.w)||a.v-b.v||b.w-a.w)
if(trials.length!==140 || trials.some(t=>!['angle','ok'].includes(t.flags))) throw Error('Review trial quality')
const wb=Workbook.create()
const [s,p,t]=['误差概览','半径对照','逐次记录'].map(n=>wb.worksheets.add(n))
const letters='ABCDEFGHIJKLMNOPQ'
const ink='#12384B', blue='#19566D',teal='#006D69',soft='#EFF6F9',mute='#425F6B'
const num='0.000', sign='+0.000;-0.000;0.000', pct='0.00%', spct='+0.00%;-0.00%;0.00%'
const R=(sh,addr)=>sh.getRange(addr)
const val=(sh,addr,x)=>{R(sh,addr).values=[[x]]}
const fmt=(sh,addr,x)=>R(sh,addr).setNumberFormat(x)
const font=(color=ink,bold=false,size=10)=>({name:'Noto Sans CJK SC',size,color,bold})
function init(sh,end,widths,title,line1,line2){
  const last=letters[widths.length-1]
  sh.showGridLines=false
  const cells=R(sh,'A1:'+last+end)
  cells.format.font=font()
  cells.format.verticalAlignment='center'
  cells.format.rowHeightPx=26
  cells.format.wrapText=false
  widths.forEach((w,i)=>{R(sh,letters[i]+'1:'+letters[i]+end).format.columnWidthPx=w})
  R(sh,'A1').format.rowHeightPx=9
  R(sh,'A2').format.rowHeightPx=38
  val(sh,'A2',title)
  R(sh,'A2').format.font=font(ink,true,15)
  R(sh,'A2:'+last+'2').format.borders={bottom:{style:'thin',color:teal}}
  for(const [i,x] of [[3,line1],[4,line2]]){
    val(sh,'A'+i,x)
    R(sh,'A'+i).format.font=font(mute)
    R(sh,'A'+i).format.rowHeightPx=27
  }
}
function head(sh,row,labels,color=blue){
  const area=R(sh,'A'+row+':'+letters[labels.length-1]+row)
  area.values=[labels]
  area.format.fill=color
  area.format.horizontalAlignment='center'
  area.format.font=font('#FFFFFF',true)
  area.format.rowHeightPx=32
  area.format.borders={insideVertical:{style:'thin',color:'#FFFFFF'}}
}
function heat(sh,range,cell){
  const rules=R(sh,range).conditionalFormats
  for(const [condition,fill,color] of [
    [cell+'>0.5','#F6BF9F','#782E0F'],
    ['AND('+cell+'>0.1,'+cell+'<=0.5)','#FBE8CD','#7C4A13'],
    [cell+'<-0.05','#D4E7F8','#104E76'],
    ['ABS('+cell+')<=0.05','#DCF1EB','#005F54']
  ])rules.addCustom('AND(ISNUMBER('+cell+'),'+condition+')',{fill,font:{color}})
}
init(t,145,[119,69,104,113,108,113,120,126,114,109,106,106,112,119],
  '逐次记录    P30W 机身轨迹',
  '来源为 2026 年 12 月 13 日 MuJoCo 3.3.7 仿真。沿用 P44 手动驾驶模型，在 200 m × 200 m 无障碍平地测试。角速度正值向左，负值向右。',
  '剔除起步 2 秒，累计偏航达 150° 且测量满 4 秒后回零，总指令最长 60 秒。机身偏航和轨迹弧角须同向且均达 50°。径向 RMS 反映轨迹偏离拟合圆的程度。')
head(t,5,['试次编号','方向','前进 m/s','旋转 rad/s','判定','拟合半径 m','路径均速 m/s','偏航均速 rad/s','偏航角 °','轨迹弧角 °','测量时长 s','采样点数','径向 RMS mm','停止条件'])
R(t,'A6:N145').values=trials.map(r=>[r.name,r.w>0?'左转':'右转',r.v,r.w,r.valid?'可辨':'角度不足',r.fitted_m??null,r.speed_m_s,r.yaw_rate_rad_s,r.body_deg,r.arc_deg??null,r.window_s,r.n,r.rmse_mm??null,r.stop_cmd_ms===60000?'达到 60 秒':'达到目标角'])
for(let i=8;i<=145;i+=4)R(t,'A'+i+':N'+(i+1)).format.fill=soft
for(const [a,b] of [['C6:D145','0.0'],['F6:G145',num],['H6:H145','+0.0000;-0.0000;0.0000'],['I6:K145','0.00'],['M6:M145','0.00']])fmt(t,a,b)
R(t,'E6:E145').conditionalFormats.addCustom('E6="角度不足"',{fill:'#FFEBC8',font:{color:'#7B480B'}})
for (const c of ['B','E','N'])R(t,c+'6:'+c+'145').format.horizontalAlignment='center'
t.freezePanes.freezeRows(5)
t.freezePanes.freezeColumns(2)

init(p,75,[107,116,109,107,109,112,107,109,112,116,105,113,113,131,131],
  '左右转弯半径对照',
  '理论半径 = 前进速度 ÷ 旋转速度幅值。偏差 = 仿真半径 − 理论半径。相对偏差 = 偏差 ÷ 理论半径。正值表示弯更宽，负值表示弯更窄。',
  '按旋转速度分组，每组 10 档前进速度。横线表示未测出可靠半径。最右侧四列为计算平均误差用的绝对值。')
head(p,5,['前进 m/s','旋转 rad/s','理论半径 m','左转 m','左偏差 m','左相对偏差','右转 m','右偏差 m','右相对偏差','左右差值 m','判定','左绝对误差率','右绝对误差率','左绝对误差 m','右绝对误差 m'])
R(p,'D5:F5').format.fill=teal
R(p,'G5:I5').format.fill='#325783'
const observed=(r,k,calc)=>'=IF(ISNUMBER('+k+r+'),'+calc+',"—")'
const pairs=[]
for(let j=0;j<70;j++){
  const a=6+2*j,b=a+1,r=6+j
  const l="'逐次记录'!",left=trials[j*2],right=trials[j*2+1]
  if(left.v!==right.v||left.w!==-right.w||left.w<=0)throw Error('direction')
  pairs.push(['='+l+'C'+a,'='+l+'D'+a,'=A'+r+'/B'+r,
    '=IF('+l+'E'+a+'="可辨",'+l+'F'+a+',"—")',observed(r,'D','D'+r+'-C'+r),observed(r,'E','E'+r+'/C'+r),
    '=IF('+l+'E'+b+'="可辨",'+l+'F'+b+',"—")',observed(r,'G','G'+r+'-C'+r),observed(r,'H','H'+r+'/C'+r),
    '=IF(COUNT(D'+r+',G'+r+')=2,ABS(D'+r+'-G'+r+'),"—")',
    '=IF(ISNUMBER(J'+r+'),"可辨","角度不足")',
    ...['F','I','E','H'].map(c=>observed(r,c,'ABS('+c+r+')'))])
  if(j%2===1)R(p,'A'+r+':O'+r).format.fill=soft
  if(j%10===0)R(p,'A'+r+':O'+r).format.borders={top:{style:'thin',color:'#79ABBB'}}
}
R(p,'A6:O75').formulas=pairs
R(p,'A6:J75').format.horizontalAlignment='right'
R(p,'K6:K75').format.horizontalAlignment='center'
R(p,'L6:O75').format.horizontalAlignment='right'
for(const [a,b] of [['A6:B75','0.0'],['C6:D75',num],['E6:E75',sign],['F6:F75',spct],['G6:G75',num],['H6:H75',sign],['I6:I75',spct],['J6:J75',num],['L6:M75',pct],['N6:O75',num]])fmt(p,a,b)
for(const c of ['F','I'])heat(p,c+'6:'+c+'75',c+'6')
p.freezePanes.freezeRows(5)
p.freezePanes.freezeColumns(2)

s.tabColor=ink
init(s,41,[127,109,128,128,145,152,136,151],
  'P30W    转弯半径误差',
  '10 档前进速度 × 7 档旋转速度 × 左右两向。每种组合各跑一次，重复仿真只用于核验。逐档半径见「半径对照」。',
  '误差率取相对偏差的绝对值，每次有效转弯等权。左右差为同一速度组合下两侧拟合半径之差的绝对值。')
head(s,5,['旋转 rad/s','可辨次数','左平均误差率','右平均误差率','合计平均误差率','平均绝对误差 m','最大误差率','平均左右差 m'])
const pair="'半径对照'!"
const overview=[]
for(let i=0;i<=7;i++){
  const x=i===7?6:6+10*i,y=i===7?75:x+9
  const agg=(c,d,op='AVERAGE')=>{
    const adr=pair+c+x+':'+d+y
    return '=IF(COUNT('+adr+')=0,"—",'+op+'('+adr+'))'
  }
  overview.push([i===7?'=SUM(B6:B12)':'=COUNT('+pair+'D'+x+':D'+y+','+pair+'G'+x+':G'+y+')',agg('L','L'),agg('M','M'),agg('L','M'),agg('N','O'),agg('L','M','MAX'),agg('J','J')])
  if(i<7) R(s,'A'+(i+6)).formulas=[['='+pair+'B'+x]]
  if(i%2===0)R(s,'A'+(i+6)+':H'+(i+6)).format.fill=soft
}
R(s,'B6:H13').formulas=overview
val(s,'A13','全部有效档')
R(s,'A13:H13').format.fill='#D8E7ED'
R(s,'A13:H13').format.font=font(ink,true)
R(s,'B6:H13').format.horizontalAlignment='right'
for(const [a,b] of [['A6:A12','0.0'],['C6:E13',pct],['F6:F13',num],['G6:G13',pct],['H6:H13',num]])fmt(s,a,b)
val(s,'A14','0.1 rad/s 档在 60 秒内没有形成足够大的圆弧。横线表示未能辨识，不计入平均值。')
R(s,'A14').format.font=font(mute)
R(s,'A14').format.rowHeightPx=31
val(s,'A15','下表各列为旋转速度幅值（rad/s）。绿色表示偏差在 ±5% 内，蓝色为偏窄超过 5%，浅橙为偏宽 10% 至 50%，深橙为偏宽超过 50%。')
R(s,'A15').format.font=font(mute)
for(const [start,label,col,shade] of [[16,'左转相对偏差','F',teal],[29,'右转相对偏差','I','#325783']]){
  val(s,'A'+start,label)
  R(s,'A'+start).format.font=font(shade,true,12)
  R(s,'A'+start).format.rowHeightPx=34
  const h=start+1,r=start+2
  head(s,h,['前进 m/s',...Array(7).fill('')],shade)
  R(s,'B'+h+':H'+h).formulas=[Array.from({length:7},(_,j)=>'=A'+(j+6))]
  fmt(s,'B'+h+':H'+h,'0.0')
  R(s,'A'+r+':H'+(r+9)).formulas=Array.from({length:10},(_,i)=>['='+pair+'A'+(i+6),...Array.from({length:7},(_,j)=>'='+pair+col+(6+10*j+i))])
  R(s,'A'+r+':H'+(r+9)).format.horizontalAlignment='right'
  R(s,'A'+r+':A'+(r+9)).format.fill=soft
  fmt(s,'A'+r+':A'+(r+9),'0.0')
  fmt(s,'B'+r+':H'+(r+9),spct)
  heat(s,'B'+r+':H'+(r+9),'B'+r)
}
wb.recalculate()
console.log((await wb.inspect({kind:'region',sheetId:s.name,range:'A5:H13',maxChars:1650})).ndjson)
console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:12}})).ndjson)
for(const [sh,range,file] of [[s,'A1:H40','summary'],[p,'A1:K20','pairs'],[t,'A1:N10','trials']]){
  const preview=await wb.render({sheetName:sh.name,range,scale:1,format:'png'})
  await fs.writeFile(path.join(src,file+'.png'),new Uint8Array(await preview.arrayBuffer()))
}
const save=await SpreadsheetFile.exportXlsx(wb)
await save.save(path.join(output,'P30W转弯半径对照.xlsx'))
