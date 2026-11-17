import pytest
from fastapi.testclient import TestClient
from app import contract, main
from app.contracts import Action, Decision, SessionRecord
from app.controller import Controller
from app.main import create_app


class StreamPolicy:
    """Trained-style fake that records the stream text it was given."""
    def __init__(self): self.seen=[]
    async def decide(self,s,stream_text):
        self.seen.append(stream_text)
        return Decision(snapshot=s,selected_action='idle',action=Action(kind='idle'),provenance='tinker')


class Clock:
    def __init__(self): self.now=100.0
    def __call__(self): return self.now


@pytest.fixture
def rig(tmp_path,monkeypatch):
    policy,clock=StreamPolicy(),Clock()
    monkeypatch.setattr(main,'Controller',lambda store,source,state=None,**kw: Controller(store,source=source,state=state,policy=policy,clock=clock,**kw))
    with TestClient(create_app(tmp_path/'state.sqlite')) as client:
        sid=client.post('/api/sessions',json={'source':'fixture'}).json()['id']
        yield client,sid,policy,clock


def send(client,sid,clock,text,revision,typing=False,dt=.5):
    clock.now+=dt
    assert client.post(f'/api/sessions/{sid}/events',json={'text':text,'revision':revision,'typing':typing}).status_code==200


def test_trace_has_one_point_per_decision_with_the_rendered_stream(rig):
    client,sid,policy,clock=rig
    send(client,sid,clock,'hello there world',1)
    client.post(f'/api/sessions/{sid}/step')
    send(client,sid,clock,'hello there world again',2)
    client.post(f'/api/sessions/{sid}/step')
    trace=client.get(f'/api/sessions/{sid}/trace').json()
    assert len(policy.seen)==2 and len(trace['points'])==2
    for i,p in enumerate(trace['points']):
        assert p['index']==i
        assert p['stream_text']==policy.seen[i]
        assert p['selected_action']=='idle' and p['action']['kind']=='idle'
        assert set(p)=={'index','event_id','stream_text','selected_action','action','scores','outcome','reason'}


def test_trace_snapshots_are_in_order_with_millisecond_times(rig):
    client,sid,policy,clock=rig
    send(client,sid,clock,'hello',1,typing=True)
    send(client,sid,clock,'hello there',2,typing=True,dt=.25)
    send(client,sid,clock,'hello there',2,typing=False,dt=1.8)
    send(client,sid,clock,'hello there!',3,typing=False,dt=.1)
    snaps=client.get(f'/api/sessions/{sid}/trace').json()['snapshots']
    assert snaps==[{'t_ms':100500,'text':'hello','typing':True},
                   {'t_ms':100750,'text':'hello there','typing':True},
                   {'t_ms':102550,'text':'hello there','typing':False},
                   {'t_ms':102650,'text':'hello there!','typing':False}]


def test_trace_includes_contract_version_and_fingerprint(rig):
    client,sid,_,_=rig
    trace=client.get(f'/api/sessions/{sid}/trace').json()
    assert set(trace)=={'contract_version','fingerprint','session_id','snapshots','ops','points'}
    assert trace['contract_version']==contract.CONTRACT_VERSION
    assert trace['fingerprint']==contract.contract_fingerprint()
    assert trace['session_id']==sid


def test_trace_of_an_unknown_session_is_404(rig):
    client,_,_,_=rig
    assert client.get('/api/sessions/nope/trace').status_code==404


def test_trace_skips_input_events_recorded_without_a_time(rig):
    client,sid,_,clock=rig
    send(client,sid,clock,'hello',1)
    app=client.app
    app.state.store.append_event(sid,'input',{'text':'old','revision':0,'typing':False})
    assert [s['text'] for s in client.get(f'/api/sessions/{sid}/trace').json()['snapshots']]==['hello']


def test_export_and_import_still_round_trip(rig):
    client,sid,_,clock=rig
    send(client,sid,clock,'hello there world',1)
    client.post(f'/api/sessions/{sid}/step')
    exported=client.get(f'/api/sessions/{sid}/export').json()
    assert exported['session']['decisions'][0]['stream_text']
    assert any(e['payload'].get('t_ms') for e in exported['events'] if e['kind']=='input')
    assert client.post('/api/sessions/import',json=exported).status_code==200


def test_a_decision_recorded_before_the_field_existed_still_loads(rig):
    client,sid,_,_=rig
    state=client.get(f'/api/sessions/{sid}').json()
    old=Decision(snapshot=state['snapshot']).model_dump()
    del old['stream_text']
    assert Decision.model_validate(old).stream_text==''
    state['decisions'].append(old)
    SessionRecord.model_validate(state)


# --- replay fidelity: the trace rebuilds the live prompts byte for byte -----------------

from app.stream import StreamBuilder


class TickingClock:
    """Starts off a whole millisecond and moves 0.37 ms on every read, like a real clock."""
    def __init__(self): self.now=100.0004
    def __call__(self):
        t=self.now; self.now+=.00037
        return t


@pytest.fixture
def ticking(tmp_path,monkeypatch):
    policy,clock,made=StreamPolicy(),TickingClock(),[]
    def factory(store,source,state=None,**kw):
        made.append(Controller(store,source=source,state=state,policy=policy,clock=clock,**kw))
        return made[-1]
    monkeypatch.setattr(main,'Controller',factory)
    with TestClient(create_app(tmp_path/'state.sqlite')) as client:
        sid=client.post('/api/sessions',json={'source':'tinker'}).json()['id']
        yield client,sid,policy,clock,made


def replay_snapshots(trace):
    sb=StreamBuilder(now=lambda: 1e9)  # a far-off clock: replay must never read it
    for s in trace['snapshots']:
        sb.observe_snapshot(s['text'],s['typing'],at=s['t_ms']/1000)
    return sb


def test_replayed_snapshots_render_the_live_stream_byte_for_byte(ticking):
    client,sid,_,clock,made=ticking
    words='one two three four five six seven eight nine ten eleven twelve'.split()
    samples=[]
    for i in range(2,len(words)+1,2):
        samples+=[(' '.join(words[:i])+' ',True,.65),(' '.join(words[:i])+' ',False,1.8)]
    samples+=[('onx '+' '.join(words[1:])+' ',True,.35),('onx '+' '.join(words[1:])+' end',False,1.8)]  # a restart
    live=[]
    for rev,(text,typing,dt) in enumerate(samples,1):
        send(client,sid,clock,text,rev,typing=typing,dt=dt)
        live.append(made[-1].stream.render(10**9))
    assert made[-1].stream.restarts==1
    trace=client.get(f'/api/sessions/{sid}/trace').json()
    assert len(trace['snapshots'])==len(samples)
    for i in range(len(samples)):
        assert replay_snapshots({'snapshots':trace['snapshots'][:i+1]}).render(10**9)==live[i]


# --- the replay gate for plan 2: ops up to each point rebuild its prompt byte for byte ----

import asyncio
import time as _time
from app.contracts import Tool
from app.trained_policy import RENDER_MAX_CHARS


class ScriptedPolicy(StreamPolicy):
    """Trained-style fake whose next action the test sets."""
    def __init__(self): super().__init__(); self.action=Action(kind='idle')
    async def decide(self,s,stream_text):
        self.seen.append(stream_text)
        return Decision(snapshot=s,selected_action=self.action.kind,action=self.action,provenance='tinker')


class ScriptedSearch:
    """Answers 'capital of Egypt' at once; any other query hangs until cancelled."""
    async def search(self,tool):
        if tool.query!='capital of Egypt':
            await asyncio.Event().wait()
        return Tool.model_validate({**tool.model_dump(),'state':'ready','sources':[
            dict(id='src',title='Egypt',url='https://example.com/egypt',excerpt='capital of Egypt: Cairo')]})


def replay(ops,upto):
    """The plan 2 consumer: apply every op with event_id <= upto to a fresh builder."""
    sb=StreamBuilder(now=lambda: 1e9)  # never read: every op carries its own time
    for op in ops:
        if op['event_id']>upto:
            break
        if op['op']=='snapshot':
            sb.observe_snapshot(op['text'],op['typing'],at=op['t_ms']/1000)
        elif op['op']=='tool':
            sb.add_tool_result(op['tool_id'],op['text'],op['status'],at=op['t_ms']/1000)
        elif op['op']=='action':
            sb.record_action(op['action'])
        elif op['op']=='restore':
            sb.resume(op['t_ms']/1000)
        else:
            raise AssertionError(op)
    return sb


def wait_for(client,sid,check,timeout=2):
    deadline=_time.monotonic()+timeout
    while _time.monotonic()<deadline:
        state=client.get(f'/api/sessions/{sid}').json()
        if check(state):
            return state
        _time.sleep(.01)
    raise AssertionError('condition not reached')


def test_replaying_ops_rebuilds_every_prompt_byte_for_byte(tmp_path,monkeypatch):
    policy,clock,made=ScriptedPolicy(),TickingClock(),[]
    def factory(store,source,state=None,**kw):
        made.append(Controller(store,source=source,state=state,policy=policy,search=ScriptedSearch(),clock=clock,**kw))
        return made[-1]
    monkeypatch.setattr(main,'Controller',factory)
    db=tmp_path/'state.sqlite'
    rev=0
    def post(client,sid,text,typing,dt):
        nonlocal rev
        rev+=1; send(client,sid,clock,text,rev,typing=typing,dt=dt)
    def step(client,sid,action):
        policy.action=action; clock.now+=.2
        assert client.post(f'/api/sessions/{sid}/step').status_code==200
    text='Underline dates. We ship June 12 '
    with TestClient(create_app(db)) as client:
        sid=client.post('/api/sessions',json={'source':'tinker'}).json()['id']
        post(client,sid,'Underline dates. We ',True,.35)
        post(client,sid,text,True,.65)
        post(client,sid,text.strip(),False,1.8)
        # A mark: recorded when the editor acknowledges it, not when it is decided.
        start=text.index('June 12')
        step(client,sid,Action(kind='mark',start=start,end=start+7,quote='June 12',category='date'))
        effect=client.get(f'/api/sessions/{sid}').json()['effects'][0]
        clock.now+=.3
        client.post(f'/api/sessions/{sid}/effects/{effect["id"]}/ack',json={'applied':True,'resulting_revision':rev})
        text=text.strip()+'. What is the capital of Egypt?'
        post(client,sid,text,True,.35); post(client,sid,text,False,1.8)
        # A lookup that comes back ready, then a decision that sees it.
        step(client,sid,Action(kind='delegate',query='capital of Egypt'))
        clock.now+=.4
        wait_for(client,sid,lambda s: s['snapshot']['tools'][0]['state']=='ready')
        step(client,sid,Action(kind='idle'))
        # A restart: an edit before the latest chunk.
        text=text.replace('Underline','Mark',1)
        post(client,sid,text,True,.35); post(client,sid,text+' Also the',False,1.8)
        step(client,sid,Action(kind='delegate',query='capital of Peru'))  # left pending at shutdown
        step(client,sid,Action(kind='idle'))
    clock.now+=5
    with TestClient(create_app(db)) as client:
        # Restore: the server restarts and rebuilds the Controller from saved state.
        restored=client.get(f'/api/sessions/{sid}').json()
        # The restart edit removed the first lookup's context; the second was interrupted.
        assert [t['state'] for t in restored['snapshot']['tools']]==['skipped','failed']
        post(client,sid,text+' Also the launch ',True,.35); post(client,sid,text+' Also the launch',False,1.8)
        step(client,sid,Action(kind='idle'))
        trace=client.get(f'/api/sessions/{sid}/trace').json()
    kinds=[op['op'] for op in trace['ops']]
    assert {'snapshot','tool','action','restore'}<=set(kinds)
    assert kinds.count('restore')==1 and kinds.count('tool')==2
    assert [op['event_id'] for op in trace['ops']]==sorted(op['event_id'] for op in trace['ops'])
    points=[p for p in trace['points'] if p['stream_text']]
    assert len(points)==6 and [p['stream_text'] for p in points]==policy.seen
    assert 'assistant_action' in points[1]['stream_text'] and 'lookup_ready' in points[2]['stream_text']
    assert 'lookup_failed' in points[-1]['stream_text']
    # The restart edit ('Underline' -> 'Mark') keeps the mark and the first lookup's result in the stream.
    assert 'June 12' in points[3]['stream_text'].split('<current_text>')[0] and 'lookup_ready' in points[3]['stream_text']
    for p in points:
        assert replay(trace['ops'],p['event_id']).render(RENDER_MAX_CHARS,version='v1')[0]==p['stream_text']


# --- the replay gate for follow-ups: a multi-span mark, a follow-up and a restart, on prompt v2 ---

class QueuePolicy(StreamPolicy):
    """Trained-style fake that returns the queued decisions in order, then idle."""
    def __init__(self,queue): super().__init__(); self.queue=list(queue)
    async def decide(self,s,stream_text):
        self.seen.append(stream_text)
        actions=self.queue.pop(0) if self.queue else [Action(kind='idle')]
        return Decision(snapshot=s,selected_action=actions[0].kind,action=actions[0],actions=actions,provenance='tinker')


def test_replaying_a_multi_span_mark_a_followup_and_a_restart_is_byte_exact(tmp_path,monkeypatch):
    monkeypatch.setenv('TINKER_PROMPT_VERSION','v2')
    text='um so uh we ship'
    policy,clock,made=QueuePolicy([[Action(kind='mark',start=0,end=2,quote='um',category='filler'),
                                    Action(kind='mark',start=6,end=8,quote='uh',category='filler')]]),TickingClock(),[]
    def factory(store,source,state=None,**kw):
        made.append(Controller(store,source=source,state=state,policy=policy,clock=clock,**kw))
        return made[-1]
    monkeypatch.setattr(main,'Controller',factory)
    db=tmp_path/'state.sqlite'
    with TestClient(create_app(db)) as client:
        sid=client.post('/api/sessions',json={'source':'tinker'}).json()['id']
        assert made[-1].prompt_version=='v2'
        client.post(f'/api/sessions/{sid}/mode',json={'mode':'live'})
        send(client,sid,clock,text,1,typing=False,dt=1.8)
        state=wait_for(client,sid,lambda s: len(s['effects'])==2)
        for e in state['effects']:
            clock.now+=.1
            client.post(f'/api/sessions/{sid}/effects/{e["id"]}/ack',json={'applied':True,'resulting_revision':1})
        # The recorded mark asks for exactly one more decision on the unchanged stream.
        wait_for(client,sid,lambda s: len(policy.seen)==2 and not s['busy'])
        assert made[-1].followups_left==contract.FOLLOWUP_CAP-1
        send(client,sid,clock,text+' now',2,typing=False,dt=1.8)
        wait_for(client,sid,lambda s: len(policy.seen)==3 and not s['busy'])
    clock.now+=5
    with TestClient(create_app(db)) as client:
        assert made[-1].followups_left==contract.FOLLOWUP_CAP
        send(client,sid,clock,text+' now ok',3,typing=False,dt=1.8)
        clock.now+=.2
        assert client.post(f'/api/sessions/{sid}/step').status_code==200
        trace=client.get(f'/api/sessions/{sid}/trace').json()
    kinds=[op['op'] for op in trace['ops']]
    assert kinds.count('restore')==1 and kinds.count('action')==1
    points=[p for p in trace['points'] if p['stream_text']]
    assert [p['stream_text'] for p in points]==policy.seen and len(points)==4
    assert '"spans": ["um", "uh"]' in points[1]['stream_text'] and '"spans"' not in points[0]['stream_text']
    for p in points:
        assert replay(trace['ops'],p['event_id']).render(RENDER_MAX_CHARS,version='v2')[0]==p['stream_text']


def test_replaying_a_multi_span_mark_a_lookup_and_an_early_edit_carries_the_history_byte_for_byte(tmp_path,monkeypatch):
    monkeypatch.setenv('TINKER_PROMPT_VERSION','v2')
    text='um so uh we ship '
    policy,clock,made=QueuePolicy([[Action(kind='mark',start=0,end=2,quote='um',category='filler'),
                                    Action(kind='mark',start=6,end=8,quote='uh',category='filler')],
                                   [Action(kind='delegate',query='capital of Egypt')]]),TickingClock(),[]
    def factory(store,source,state=None,**kw):
        made.append(Controller(store,source=source,state=state,policy=policy,search=ScriptedSearch(),clock=clock,**kw))
        return made[-1]
    monkeypatch.setattr(main,'Controller',factory)
    rev=0
    def post(client,sid,t,typing,dt):
        nonlocal rev
        rev+=1; send(client,sid,clock,t,rev,typing=typing,dt=dt)
    def step(client,sid):
        clock.now+=.2
        assert client.post(f'/api/sessions/{sid}/step').status_code==200
    with TestClient(create_app(tmp_path/'state.sqlite')) as client:
        sid=client.post('/api/sessions',json={'source':'tinker'}).json()['id']
        post(client,sid,text,True,.35); post(client,sid,text.strip(),False,1.8)
        step(client,sid)
        for e in client.get(f'/api/sessions/{sid}').json()['effects']:
            clock.now+=.1
            client.post(f'/api/sessions/{sid}/effects/{e["id"]}/ack',json={'applied':True,'resulting_revision':rev})
        text=text.strip()+' What is the capital of Egypt?'
        post(client,sid,text,True,.35); post(client,sid,text,False,1.8)
        step(client,sid)
        clock.now+=.4
        wait_for(client,sid,lambda s: s['snapshot']['tools'][0]['state']=='ready')
        step(client,sid)
        # An early edit (before the latest chunk) restarts the stream; the history is carried.
        text=text.replace('so','SO',1)
        post(client,sid,text,True,.35); post(client,sid,text+' Also',False,1.8)
        step(client,sid)
        trace=client.get(f'/api/sessions/{sid}/trace').json()
    assert made[-1].stream.restarts==1
    points=[p for p in trace['points'] if p['stream_text']]
    assert [p['stream_text'] for p in points]==policy.seen and len(points)==4
    after=points[-1]['stream_text']
    assert '"spans": ["um", "uh"]' in after and 'lookup_ready' in after and 'capital of Egypt: Cairo' in after
    assert after.index('<assistant_action after=0>')<after.index('lookup_0')
    for p in points:
        assert replay(trace['ops'],p['event_id']).render(RENDER_MAX_CHARS,version='v2')[0]==p['stream_text']
