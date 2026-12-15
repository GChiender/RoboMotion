"""Local LangGraph coordinator. No device or external provider is attached."""
import sys
from pathlib import Path
from typing import TypedDict
sys.path.append(str(Path.home()/'Workspace/RoboDog/Tools/patrol_agent/.venv/lib/python3.11/site-packages'))
from langgraph.graph import StateGraph,START,END

class Task(TypedDict,total=False):
    pending:list
    results:list
    active:str
    state:str
    error:dict
    unfinished:list
    events:list

EXPECTED=dict(qualified=1,approved=3,panels=3,completed=1,unknown=0,restarts=1,prior_both=1,pending_capture=0)

def drive(orders,runner,record=lambda row:None):
    if not orders:raise ValueError('empty schedule')
    def event(m,site,action,**extra):
        row=dict(step=len(m['events']),site=site,arm=orders[site],action=action,**extra)
        record(row)
        return [*m['events'],row]
    def select(m):
        site,*tail=m['pending']
        return dict(active=site,pending=tail,events=event(m,site,'DISPATCH'))
    def confirm(m):
        site=m['active']
        try:
            r=runner(site)
            if (r['site']!=site or r['device'] is not False or r['timing']!=orders[site] or
                any(type(r[k]) is not int for k in EXPECTED) or not 0<=r['approved']<=r['panels']<=3):
                raise ValueError('invalid receipt')
            slots=r.get('within_slots',list(range(1,r['approved']+1)))
            if (len(slots)!=r['approved'] or any(type(n)!=int or not 1<=n<=r['panels'] for n in slots)
                or slots!=sorted(set(slots))):raise ValueError('inconsistent station order')
            done=(all(r[k]==v for k,v in EXPECTED.items()) and r['fault_ms'] is None and r['terminal']=='complete')
            state=('NEXT' if m['pending'] else 'COMPLETED') if done else 'REVIEW'
            detail=dict(terminal=r['terminal'],fault_ms=r['fault_ms'],approved=r['approved'])
            # An incomplete pose proof needs the caller's ordered station results.
            failed=[n for n in range(1,4) if n not in slots]
        except Exception as exc:
            return dict(state='REVIEW',unfinished=[1,2,3],error=dict(site=site,kind=type(exc).__name__),
                  events=event(m,site,'REVIEW',terminal='unverified'))
        return dict(state=state,results=[*m['results'],r],unfinished=failed,events=event(m,site,state,**detail))
    graph=StateGraph(Task)
    graph.add_node('select',select)
    graph.add_node('confirm',confirm)
    graph.add_edge(START,'select')
    graph.add_edge('select','confirm')
    graph.add_conditional_edges('confirm',lambda m:'select' if m['state']=='NEXT' else END)
    return graph.compile().invoke(dict(pending=list(orders),events=[],results=[]),
                config={'recursion_limit':2*len(orders)+4,'callbacks':[]})
