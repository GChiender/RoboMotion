from s2r_unified.dispatch import HOME,pin,submit,plan,require,digest,json
out=HOME/'调度'
out.mkdir(exist_ok=True)
if not (HOME/'排单依据.json').exists():pin()
for k,mode,sites in [(t,t,plan()[1]) for t in ('native','clean','pauseC','pauseR','seven','missing','releaseR')]+[
    ('原七档','odd',['V702','V703']),('对照','pauseC',['V721','V702']),('双侧','both',['V707','V702'])]:
    report=submit(mode,sites)
    require('error' not in report,str(k)+' '+str(report.get('error')))
    text=json.dumps(report,ensure_ascii=False,indent=2)+'\n'
    file=out/(k+'.json')
    if file.exists():require(file.read_text()==text,'queue mismatch')
    else:
        with file.open('x') as f:f.write(text)
    print(k,report['state'],len(report['results']),len(report['pending']),flush=True)
