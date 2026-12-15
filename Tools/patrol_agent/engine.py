"""Single-site offline LangGraph replay. Only SQLite writes, no device drivers."""
import hashlib
import json
import sqlite3
from typing import TypedDict
from langgraph.graph import START, END, StateGraph
from protocol import Config, GateCommand, Request, Tick, PROFILES, validate_reply
from interlocks import Guard
from router import route, scripted_providers

class Flow(TypedDict, total=False):
    tick: dict
    memory: dict
    result: dict
    result_guard: dict
    plan: bool

def finish(data, status, reason, effects=(), **extra):
    result={'status':status,'reason':reason,'effects':list(dict.fromkeys(effects)),**extra}
    return dict(memory=data['memory'],result=result,plan=False)

def review(data, reason, effects=()):
    data['memory']['fault']=reason
    return finish(data,'REVIEW',reason,[*effects,'STOP','ALERT'])

def action_id(m):
    return f"{m['key']}:{m['epoch']}:{m['cursor']}"

def current(m):
    return m['queue'][0] if m['queue'] else None

def authorize(data):
    """Check one fresh observation, even if a plan was accepted earlier."""
    m,t=data['memory'],data['tick']
    o=t['obs']
    local=Guard(**m['guard'])
    if o['robot']!=m['robot']:
        # Virtual time is provided by the local replay clock. Ignore the foreign scene.
        local.fault='wrong_robot'
        t['operator']=None
    if m['terminal']:
        return finish(data,m['terminal'],'closed')
    op=t['operator']
    if op=='pause':m['paused']=True
    if op=='resume':m['paused']=False
    if op=='cancel':m['cancel']=True
    if op=='replan':
        if m['active'] or local.visit:
            m['fault']='unresolved_action'
            m['queue']=m['queue'][:1]
            m['replace']=True
        else:
            m['queue']=[]
            m['epoch']+=1
    ack=o['gate'] or {}
    if (local.visit and not local.crossing and op in ('cancel','reconcile')
            and o['stopped'] and o['at_gate']==local.door and o['kind']=='gate'
            and o['fresh'] and o['pose_ok'] and o['healthy'] and not o['estop']):
        local.visit=local.door=local.opened_ms=local.sent_ms=None
        local.fault=None
        m['fault']=None
    # In a doorway, manual recovery additionally requires matching, current tail evidence.
    confirmed_exit=(local.crossing and ack.get('tail_clear') is True and ack.get('fresh') is True
                    and ack.get('door')==local.door and ack.get('visit')==local.visit)
    if op=='reconcile' and o['stopped'] and (not local.visit or confirmed_exit):
        # A trusted local operator may clear a latched fault, never infer completion.
        if not m['active'] or t['feedback']:
            m['fault']=None
            local.fault=None
            local.clear_since=None
            if not m['active']:
                m['queue']=[]
                m['epoch']+=1
    step=current(m)
    gate=step and step['skill']=='pass_gate'
    start_gate=(gate and not m['active'] and not m['paused'] and not m['cancel']
                and not m['fault'] and not t['feedback'] and o['at_gate']==step['door'] and o['kind']=='gate')
    door=local.door or (step['door'] if start_gate else None)
    visit=local.visit or (action_id(m) if start_gate else None)
    if local.visit and not local.crossing and (m['cancel'] or m['paused'] or m['fault']):
        local.fault=local.fault or 'interrupted_entry'
    if o['kind']=='person':o['person']=True
    if o['kind']=='unknown' or (o['evidence'] or {}).get('unknown'):o['fresh']=False
    if local.visit and not local.crossing and (o['at_gate']!=door or not o['stopped']):
        local.fault=local.fault or 'left_wait_line'
    # A foreign robot's scene cannot change this robot's occupancy latch.
    # Its trusted local tick still drives the existing fault and door-hold renewal.
    local_obs = o if o['robot'] == m['robot'] else {'t_ms': o['t_ms']}
    g=local.step(local_obs,door=door,visit=visit)
    m['guard']=local.snapshot()
    effects=g['effects']
    if g['status']=='CLEARED':m['passed']=True
    if g['status']=='REVIEW':return review(data,g['reason'],effects)
    if m['fault']:return review(data,m['fault'],effects)
    if m['cancel']:
        if local.visit or not o['stopped']:return review(data,'cancel_pending',effects)
        m.update(terminal='CANCELLED',queue=[],active=None)
        return finish(data,'CANCELLED','cancelled',['STOP',*effects])
    if m['active'] and o['t_ms']-m['started_ms']>=30000 and op!='reconcile':
        return review(data,'action_timeout',effects)
    if g['status']=='HOLD' or m['paused']:
        if t['feedback'] is not None:
            if (not m['active'] or t['feedback']['action_id']!=m['active']
                    or t['feedback']['robot']!=m['robot'] or not o['stopped']
                    or m.get('pending_fb',t['feedback'])!=t['feedback']):
                return review(data,'receipt_while_held',effects)
            m['pending_fb']=t['feedback']
        if m['active']:m['suspended']=True
        return finish(data,'PAUSED' if m['paused'] else 'HOLD','paused' if m['paused'] else g['reason'],
                      [*effects,'STOP'],visit=visit)
    if gate and not (local.visit or m['passed']):
        return review(data,'wrong_wait_line',effects)
    if (step and not gate and o['kind']=='gate' and
            step['skill'] not in ('observe','look','inspect','align')):
        return review(data,'unexpected_gate',effects)
    if step and step['skill']=='center' and (not o['geometry'] or o['geometry']['width_m']<1.45):
        return review(data,'center_geometry_unconfirmed',effects)
    if step and step['skill']=='arc' and not m['active']:
        geo=o['geometry']
        if not geo or not (1.45<=min(geo['width_m'],geo['out_width_m']) and
                           max(geo['width_m'],geo['out_width_m'])<=2.31 and
                           59<=abs(geo['angle_deg'])<=121 and
                           (geo['angle_deg']>0)==(step['direction']=='left')):
            return review(data,'arc_geometry_unconfirmed',effects)
    if step and step['skill']=='detour' and not o['detour_clear']:
        return review(data,'detour_unverified',effects)
    return dict(memory=m,result_guard=g,plan=False)

def dispatch(data):
    m,t=data['memory'],data['tick']
    o,fb=t['obs'],t['feedback']
    effects=data['result_guard']['effects']
    step=current(m)
    if 'pending_fb' in m:
        if fb and fb!=m['pending_fb']:return review(data,'receipt_conflict',effects)
        fb=m.pop('pending_fb')
    if fb:
        if (not m['active'] or fb['robot']!=m['robot'] or fb['action_id']!=m['active']):
            return review(data,'unmatched_receipt',effects)
        if not (fb['success'] and fb['stopped'] and o['stopped'] and fb['error_m']<=.08 and fb['error_deg']<=5):
            return review(data,'arrival_unconfirmed',effects)
        if step['skill']=='pass_gate' and not m['passed']:
            return review(data,'tail_unconfirmed',effects)
        m['cursor']+=1
        m['queue'].pop(0)
        m.update(active=None,passed=False,suspended=False)
        if m.pop('replace',False):
            m['epoch']+=1
            m['queue']=[]
        if m['cursor']==len(m['route']):m['terminal']='COMPLETED'
        # Renew approval at every new visit. Old plan never authorizes the next gate on its own.
        if current(m) and current(m)['skill']=='pass_gate':m['queue']=[]
        return finish(data,m['terminal'] or 'STEP_DONE','measured',effects,feedback=fb)
    if m['active']:
        if m['suspended']:
            if not o['stopped']:return review(data,'stop_unconfirmed',effects)
            m['suspended']=False
            effects=[*effects,'RESUME']
        return finish(data,'RUNNING','await_receipt',effects,action_id=m['active'])
    if not o['stopped']:return review(data,'not_stopped',effects)
    if not step:
        return dict(plan=True)
    if step['skill']=='pass_gate' and data['result_guard']['status']!='CROSS':
        return review(data,'gate_not_open',effects)
    m['active']=action_id(m)
    m['started_ms']=o['t_ms']
    return finish(data,'ACCEPTED','simulated',[*effects,'EXECUTE'],action_id=m['active'],
                  adapter=PROFILES[m['robot']]['adapter'],action=step)

def decide(data):
    m,t=data['memory'],data['tick']
    o=t['obs']
    # Only this projection is handed to a model. The local evidence and frame never leave it.
    request=dict(version='1.0',request_id=action_id(m)+':'+o['event_id'],robot=m['robot'],
                 allowed=m['route'][m['cursor']:],
                 event={k:o[k] for k in ('kind','t_ms','at_gate','person','occupied','visible','pose_ok','depth_ok','geometry')},
                 limits={'advance_mps':PROFILES[m['robot']]['advance_mps']})
    try:
        request=Request.model_validate(request).model_dump()
        providers=scripted_providers(t['models'])
        result=route(request,providers,lambda raw:validate_reply(raw,request))
    except (ValueError,TypeError,RecursionError):
        return review(data,'bad_provider_spec')
    cmd=result['command']
    trace={'request':request,'model':result}
    if cmd is None or cmd['decision']=='HOLD':
        return finish(data,'HOLD',result['reason'] if not cmd else 'model_hold',['STOP'],**trace)
    if cmd['decision']=='REVIEW':
        m['fault']='model_review'
        return finish(data,'REVIEW',m['fault'],['STOP','ALERT'],**trace)
    m['queue']=cmd['steps']
    return finish(data,'QUEUED','await_next_observation',[],**trace)

def _compile():
    g=StateGraph(Flow)
    for name,fn in [('interlock',authorize),('gateway',dispatch),('models',decide)]:g.add_node(name,fn)
    g.add_edge(START,'interlock')
    g.add_conditional_edges('interlock',lambda d:END if d.get('result') else 'gateway')
    g.add_conditional_edges('gateway',lambda d:'models' if d.get('plan') else END)
    g.add_edge('models',END)
    return g.compile()

GRAPH=_compile()
def dump(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def footprint(v):return hashlib.sha256(dump(v).encode()).hexdigest()

class Engine:
    """Commit each simulated effect and deduplication key in the same transaction."""
    def __init__(self,mission,db=':memory:'):
        self.config=Config.model_validate(mission).model_dump()
        c=self.config
        self.key=f"{c['mission_id']}:{c['robot']}:{c['revision']}"
        self.db=sqlite3.connect(db,timeout=2)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (mission TEXT PRIMARY KEY, digest TEXT, state TEXT, open INTEGER);
            CREATE TABLE IF NOT EXISTS events (mission TEXT, event TEXT, digest TEXT, answer TEXT,
                                              PRIMARY KEY(mission,event));
        """)
        self.initial=True
    def close(self):
        self.db.close()
    def step(self,tick):
        t=Tick.model_validate(tick).model_dump()
        o=t['obs']
        event=o['event_id']
        token=footprint(t)
        db=self.db
        with db:
            db.execute('BEGIN IMMEDIATE')
            prior=db.execute('SELECT digest,state FROM sessions WHERE mission=?',(self.key,)).fetchone()
            if prior and prior[0]!=footprint(self.config):raise ValueError('mission revision conflict')
            duplicate=db.execute('SELECT digest,answer FROM events WHERE mission=? AND event=?',(self.key,event)).fetchone()
            if duplicate and duplicate[0]==token:
                return dict(status='DUPLICATE',reason='replay',effects=[],event_id=event,
                            prior_status=json.loads(duplicate[1])['status'],mission=self.key)
            if db.execute('SELECT 1 FROM sessions WHERE open=1 AND mission<>?',(self.key,)).fetchone():
                return dict(status='HOLD',reason='route_busy',effects=[],event_id=event,mission=self.key)
            if prior:
                m=json.loads(prior[1])
                if self.initial and not m['terminal']:
                    m['guard']=Guard.restore(m['guard']).snapshot()
                    m['fault']='restart_check'
            else:
                m={**self.config,'key':self.key,'cursor':0,'epoch':0,'queue':[],'active':None,'terminal':None,
                   'guard':Guard().snapshot(),'paused':False,'suspended':False,'cancel':False,'fault':None,'passed':False}
            if duplicate:
                m['fault']='event_conflict'
                t['operator']=None
            old_gate=m['guard']
            data=GRAPH.invoke({'tick':t,'memory':m})
            m=data['memory']
            result=dict(data['result'],mission=self.key,event_id=event,t_ms=o['t_ms'],cursor=m['cursor'],offline=True)
            # Preserve the trusted visit even after the final local release.
            for op in result['effects']:
                if op not in ('REQUEST_OPEN','RENEW_OPEN','STOP_RENEW'):continue
                ctx=m['guard'] if op=='REQUEST_OPEN' else old_gate
                seq=0 if op=='REQUEST_OPEN' else m['gate_sequence']+1
                m['gate_sequence']=seq
                result['gate_command']=GateCommand(version='1.0',robot=m['robot'],operation=op,door=ctx['door'],
                    visit=ctx['visit'],sequence=seq,delivery_id=f"{ctx['visit']}:{seq}",offline=True).model_dump()
            db.execute('INSERT OR REPLACE INTO sessions VALUES(?,?,?,?)',
                       (self.key,footprint(self.config),dump(m),int(not m['terminal'])))
            if not duplicate:
                db.execute('INSERT INTO events VALUES(?,?,?,?)',(self.key,event,token,dump(result)))
        self.initial=False
        return result
