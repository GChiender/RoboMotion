"""Only typed, locally authorized proposals can cross the model boundary."""
import json
from pathlib import Path
from typing import Annotated, Literal, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator

class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)

Robot = Literal['P30','P30W']
Tag = Annotated[str, Field(pattern=r'^[A-Za-z0-9_.-]{1,64}$')]
Ref = Annotated[str, Field(pattern=r'^[A-Za-z0-9_.:-]{1,230}$')]
Target = Literal['elevator','front_desk','blue_corner','checkpoint','gate_A','gate_B','narrow_1','narrow_2']
# Synthetic profiles only. They enable no SDK or motor output.
PROFILES = {'P30': {'adapter':'sim_legged','advance_mps':.30},
            'P30W':{'adapter':'sim_wheel_legged','advance_mps':.20}}

class Advance(Strict):
    skill: Literal['advance']
    distance_m: float = Field(gt=0, le=.5)
    max_speed_mps: float = Field(gt=0, le=.3)

class Look(Strict):
    skill: Literal['look']
    angle_deg: float = Field(ge=-45,le=45)

class Local(Strict):
    skill: Literal['center','observe','return_home','detour']

class Waypoint(Strict):
    skill: Literal['navigate','align','inspect']
    target: Target

class Arc(Strict):
    skill: Literal['arc']
    direction: Literal['left','right']

class PassGate(Strict):
    skill: Literal['pass_gate']
    door: Literal['A','B']

Action = Annotated[Union[Advance,Look,Local,Waypoint,Arc,PassGate],Field(discriminator='skill')]

class Reply(Strict):
    version: Literal['1.0']
    robot: Robot
    request_id: Ref
    decision: Literal['EXECUTE','HOLD','REVIEW']
    steps: list[Action] = Field(max_length=48)

    @model_validator(mode='after')
    def consistent(self):
        if (self.decision=='EXECUTE') != bool(self.steps):
            raise ValueError('only EXECUTE requires a nonempty list')
        return self

class Gate(Strict):
    door: Literal['A','B']
    visit: Ref
    full: bool
    held: bool
    width_ok: bool
    clear: bool
    tail_clear: bool
    zone_clear: bool|None=None
    fresh: bool

class Geometry(Strict):
    frame: int=Field(ge=0)
    width_m: float=Field(gt=0,le=30)
    out_width_m: float=Field(gt=0,le=30)
    front_m: float=Field(gt=0,le=40)
    angle_deg: float=Field(ge=-180,le=180)

class Summary(Strict):
    geometry: Geometry|None=None
    kind: Literal['corridor','person','obstacle','gate','inspection','unknown']
    t_ms: int=Field(ge=0, le=2**53-1)
    pose_ok: bool
    depth_ok: bool
    visible: bool
    person: bool
    occupied: bool
    at_gate: Literal['A','B']|None=None

class Limits(Strict):
    advance_mps: float=Field(gt=0,le=.30)

class Request(Strict):
    version: Literal['1.0']
    robot: Robot
    request_id: Ref
    allowed: list[Action]=Field(min_length=1,max_length=48)
    event: Summary
    limits: Limits

class Observation(Summary):
    event_id: Tag
    robot: Robot
    fresh: bool
    healthy: bool
    connected: bool
    estop: bool
    stopped: bool
    # Local independent path measurement. Omit absent proof from serialized legacy ticks
    # so existing replay-ledger event digests still match after upgrading.
    clearance_confirmed: bool=Field(default=False, exclude_if=lambda v: v is False)
    clearance_observed_ms: int|None=Field(default=None, ge=0, le=2**53-1, exclude_if=lambda v: v is None)
    clearance_source: Tag|None=Field(default=None, exclude_if=lambda v: v is None)
    clearance_clock: Tag|None=Field(default=None, exclude_if=lambda v: v is None)
    gate: Gate|None=None
    detour_clear: bool=False
    evidence: dict|None=None

class GateCommand(Strict):
    version: Literal['1.0']
    robot: Robot
    operation: Literal['REQUEST_OPEN','RENEW_OPEN','STOP_RENEW']
    door: Literal['A','B']
    visit: Ref
    sequence: int=Field(ge=0)
    delivery_id: Ref
    offline: Literal[True]

class Feedback(Strict):
    robot: Robot
    action_id: Ref
    success: bool
    stopped: bool
    error_m: float=Field(ge=0)
    error_deg: float=Field(ge=0)

class Tick(Strict):
    obs: Observation
    models: list[dict]=Field(default_factory=list,max_length=8)
    feedback: Feedback|None=None
    operator: Literal['pause','resume','cancel','replan','reconcile']|None=None

class Config(Strict):
    version: Literal['1.0']
    robot: Robot
    mission_id: Tag
    revision: int=Field(ge=1,le=999999)
    route: list[Action]=Field(min_length=1,max_length=48)

class Mission(Config):
    ticks: list[Tick]=Field(min_length=1,max_length=5000)

def parse_json(text,limit=65536):
    def pairs(items):
        out={}
        for key,val in items:
            if key in out:raise ValueError('duplicate JSON field')
            out[key]=val
        return out
    def invalid(_):raise ValueError('nonfinite number')
    if not isinstance(text,str) or len(text.encode())>limit:raise ValueError('invalid message size')
    try:
        obj=json.loads(text,object_pairs_hook=pairs,parse_constant=invalid)
        json.dumps(obj,allow_nan=False,ensure_ascii=False).encode()
        return obj
    except RecursionError as exc:raise ValueError('JSON nesting') from exc

def validate_reply(raw,request):
    data=parse_json(raw)
    if isinstance(data,dict) and set(data)=={'tool','arguments'} and data['tool']=='propose_route':
        data=data['arguments']
        if isinstance(data,str):data=parse_json(data)
    reply=Reply.model_validate(data).model_dump()
    if any(reply[k]!=request[k] for k in ('version','robot','request_id')):
        raise ValueError('wrong or stale request')
    allowed=request['allowed']
    if len(reply['steps'])>len(allowed):raise ValueError('route overflow')
    for step,approved in zip(reply['steps'],allowed):
        if step['skill']!=approved['skill']:raise ValueError('unapproved skill')
        if step['skill']=='advance':
            if (step['distance_m']>approved['distance_m'] or
                step['max_speed_mps']>min(PROFILES[reply['robot']]['advance_mps'],approved['max_speed_mps'])):
                raise ValueError('outside local envelope')
        elif step['skill']=='look':
            a,b=step['angle_deg'],approved['angle_deg']
            if a*b<=0 or abs(a)>abs(b):raise ValueError('angle outside envelope')
        elif step!=approved:raise ValueError('unapproved target')
    return reply

def export_schemas():
    out=Path(__file__).parent/'schemas'
    out.mkdir(exist_ok=True)
    for name,model in [('request',Request),('decision',Reply),('observation',Observation),('receipt',Feedback),('gate_command',GateCommand),('replay',Mission)]:
        schema={'$schema':'https://json-schema.org/draft/2020-12/schema',**model.model_json_schema()}
        if model is Reply:
            schema['allOf']=[{'if':{'properties':{'decision':{'const':'EXECUTE'}}},
                              'then':{'properties':{'steps':{'minItems':1}}},
                              'else':{'properties':{'steps':{'maxItems':0}}}}]
        (out/(name+'.schema.json')).write_text(json.dumps(schema,indent=2)+'\n')
if __name__=='__main__':export_schemas()
