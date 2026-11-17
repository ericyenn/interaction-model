import asyncio
import pytest
from app.contracts import Action, Decision, EffectAck
from app.controller import Controller
from app.store import Store
from app.trained_policy import TOO_LONG, TrainedPolicy, TrainedTransport

FILLER_TEXT='underline filler words\nThis is basically a test.'


class PendingPolicy:
    def __init__(self): self.started=asyncio.Event(); self.release=asyncio.Event(); self.calls=0
    async def decide(self,s):
        self.calls+=1; self.started.set(); await self.release.wait()
        return Decision(snapshot=s,selected_action='mark',action=Action(kind='mark',start=0,end=2,quote='um',category='filler'))


class FixedPolicy:
    """Fixture-style fake: decide(snapshot) returns the same action every time."""
    def __init__(self,action): self.action=action; self.calls=0
    async def decide(self,s):
        self.calls+=1
        return Decision(snapshot=s,selected_action=self.action.kind,action=self.action)


class CountingPolicy(FixedPolicy):
    def __init__(self): super().__init__(Action(kind='idle'))


class StreamPolicy:
    """Trained-style fake: decide(snapshot, stream_text)."""
    def __init__(self,action=None,transport=None):
        self.action=action or Action(kind='idle'); self.seen=[]
        if transport is not None:
            self.transport=transport
    async def decide(self,s,stream_text):
        self.seen.append(stream_text)
        return Decision(snapshot=s,selected_action=self.action.kind,action=self.action,provenance='tinker')


class FitTransport:
    def __init__(self,dropped=False,too_long=False):
        self.dropped,self.too_long,self.prepared,self.scored=dropped,too_long,0,0
    async def prepare(self): self.prepared+=1
    def fit(self,render):
        if self.too_long:
            raise ValueError(TOO_LONG)
        text,_=render(10**9)
        return text,[1,2,3],self.dropped
    def prefix(self,stream_text): return [1,2,3]
    async def score_names(self,prefix):
        self.scored+=1
        raise AssertionError('No paid call expected')


def setup(tmp_path,policy=None,source='fixture',clock=None):
    kwargs={'clock':clock} if clock else {}
    return Controller(Store(tmp_path/'state.sqlite'),source=source,policy=policy,**kwargs)


# --- carried over (rewritten for one box) ----------------------------------------

async def test_pause_invalidates_inflight_effect(tmp_path):
    policy=PendingPolicy(); c=setup(tmp_path,policy)
    await c.input(text='um hello',revision=1,typing=False)
    job=asyncio.create_task(c.step()); await policy.started.wait()
    await c.set_mode('paused'); policy.release.set(); await job
    assert not c.state['effects']
    assert c.state['decisions'][-1]['outcome'] == 'blocked'


async def test_step_executes_one_decision_and_stays_paused(tmp_path):
    c=setup(tmp_path)
    await c.input(text='Underline filler words\num hello',revision=1,typing=False)
    await c.step()
    assert c.state['snapshot']['mode']=='paused'
    assert len(c.state['decisions'])==1
    effect=c.state['effects'][0]
    assert effect['action']['quote']=='um'
    await c.ack(effect['id'],EffectAck(applied=True,resulting_revision=1))
    assert c.state['decisions'][-1]['outcome']=='executed'
    await c.ack(effect['id'],EffectAck(applied=True,resulting_revision=1))
    assert len(c.state['decisions'])==1


async def test_quotes_cannot_authorize_mutation_and_unknown_idle_does_not_poll(tmp_path):
    c=setup(tmp_path)
    await c.input(text='"underline filler words" um',revision=1,typing=False)
    await c.step()
    assert c.state['decisions'][-1]['selected_action']=='idle'
    assert not c.state['effects']
    await asyncio.sleep(.02)
    assert len(c.state['decisions'])==1


# --- one-box rules ------------------------------------------------------------------

@pytest.mark.parametrize('texts',[[],['   \n\t '],['hello there',''],['hello there','  \n ']],
                         ids=['empty','whitespace','deleted','deleted-to-whitespace'])
@pytest.mark.parametrize('source',['fixture','tinker'])
async def test_empty_box_makes_no_model_call(tmp_path,texts,source):
    policy=CountingPolicy() if source=='fixture' else StreamPolicy(transport=FitTransport())
    c=setup(tmp_path,policy,source)
    for rev,text in enumerate(texts,1):
        await c.input(text=text,revision=rev,typing=False)
    decision=await c.step()
    assert getattr(policy,'calls',0)==0 and getattr(policy,'seen',[])==[]
    if source=='tinker':
        assert policy.transport.prepared==0
    assert decision.selected_action=='idle' and decision.action.kind=='idle'
    assert c.state['status']=='Nothing to read yet'
    assert c.state['decisions'][-1]['reason']=='Nothing to read yet'


async def test_mark_executes_on_inferred_instruction_without_prompt_field(tmp_path):
    c=setup(tmp_path)
    await c.input(text=FILLER_TEXT,revision=1,typing=False)
    decision=await c.step()
    assert decision.provenance=='fixture' and decision.scores.provenance=='fixture'
    effect=c.state['effects'][0]
    assert effect['action']['kind']=='mark' and effect['action']['quote']=='basically'
    assert FILLER_TEXT[effect['action']['start']:effect['action']['end']]=='basically'


async def test_instruction_line_itself_is_not_marked(tmp_path):
    c=setup(tmp_path)
    await c.input(text='underline animal words like cat\nThe otter slept.',revision=1,typing=False)
    await c.step()
    assert c.state['effects'][0]['action']['quote']=='otter'


async def test_quoted_instruction_is_not_followed(tmp_path):
    c=setup(tmp_path)
    await c.input(text='He said "underline filler words" basically.',revision=1,typing=False)
    decision=await c.step()
    assert decision.selected_action=='idle'
    assert not c.state['effects']


async def test_instruction_inside_a_multiline_quote_is_not_followed(tmp_path):
    c=setup(tmp_path)
    await c.input(text='She wrote: "\nunderline filler words\n" and basically left.',revision=1,typing=False)
    assert (await c.step()).selected_action=='idle'


async def test_respond_waits_while_typing(tmp_path):
    c=setup(tmp_path,FixedPolicy(Action(kind='respond',text='Here is an answer.')))
    await c.input(text='What rhymes with orange?',revision=1,typing=True)
    await c.step()
    assert c.state['decisions'][-1]['outcome']=='waiting'
    assert not c.state['cards']
    await c.input(text='What rhymes with orange?',revision=1,typing=False)
    await c.step()
    assert c.state['decisions'][-1]['outcome']=='executed'
    assert c.state['cards'][-1]['text']=='Here is an answer.'


async def test_mark_does_not_wait_for_a_typing_pause(tmp_path):
    c=setup(tmp_path,FixedPolicy(Action(kind='mark',start=0,end=2,quote='um',category='filler')))
    await c.input(text='um hello',revision=1,typing=True)
    await c.step()
    assert c.state['effects'][0]['action']['quote']=='um'


async def test_duplicate_mark_is_skipped(tmp_path):
    c=setup(tmp_path,FixedPolicy(Action(kind='mark',start=0,end=2,quote='um',category='filler')))
    await c.input(text='um hello',revision=1,typing=False)
    await c.step()
    effect=c.state['effects'][0]
    await c.ack(effect['id'],EffectAck(applied=True,resulting_revision=1))
    await c.step()
    assert c.state['decisions'][-1]['outcome']=='skipped'
    assert not c.state['effects']


async def test_mark_span_must_match_the_current_text(tmp_path):
    c=setup(tmp_path,FixedPolicy(Action(kind='mark',start=0,end=2,quote='uh',category='filler')))
    await c.input(text='um hello',revision=1,typing=False)
    await c.step()
    assert c.state['decisions'][-1]['outcome']=='blocked'
    assert not c.state['effects']


async def test_undo_suppressed_mark_is_blocked_without_a_prompt_version_match(tmp_path):
    c=setup(tmp_path,FixedPolicy(Action(kind='mark',start=0,end=2,quote='um',category='filler')))
    await c.input(text='um hello',revision=1,typing=False,undo_suppressions=[dict(start=0,end=2,quote='um',prompt_version=7)])
    await c.step()
    assert c.state['decisions'][-1]['outcome']=='blocked'
    assert 'Undo' in c.state['decisions'][-1]['reason']


async def test_document_edit_is_never_executed(tmp_path):
    c=setup(tmp_path,FixedPolicy(Action(kind='integrate',destination='document',start=0,end=3,quote='um ',replacement='',category='filler')))
    await c.input(text='Remove filler words\num hello',revision=1,typing=False)
    await c.step()
    assert c.state['decisions'][-1]['outcome']=='blocked'
    assert not c.state['effects']


async def test_stale_result_is_dropped(tmp_path):
    policy=PendingPolicy(); c=setup(tmp_path,policy)
    await c.input(text='um hello',revision=1,typing=False)
    job=asyncio.create_task(c.step()); await policy.started.wait()
    # A stale mark is now re-found in the current text, so the word is removed here.
    await c.input(text='hello there',revision=2,typing=True)
    policy.release.set(); await job
    assert c.state['decisions'][-1]['outcome']=='blocked'
    assert 'no longer' in c.state['decisions'][-1]['reason']
    assert not c.state['effects']


async def test_failed_policy_is_visible_and_not_retried_automatically(tmp_path):
    class Broken:
        calls=0
        async def decide(self,s):
            Broken.calls+=1
            raise RuntimeError('secret provider detail')
    c=setup(tmp_path,Broken())
    await c.input(text='some words',revision=1,typing=False)
    await c.set_mode('live')
    for _ in range(100):
        if c.state['decisions']:
            break
        await asyncio.sleep(.02)
    await asyncio.sleep(.3)
    assert Broken.calls==1 and len(c.state['decisions'])==1
    recorded=c.state['decisions'][-1]
    assert recorded['outcome']=='failed' and recorded['action'] is None
    assert 'secret' not in recorded['reason']
    assert c.state['status']==recorded['reason']
    await c.close()


async def test_legacy_prompt_fields_are_inert(tmp_path):
    c=setup(tmp_path)
    await c.input(text='This is basically a test.',revision=1,prompt='Underline filler words',prompt_version=3,typing=False)
    assert (await c.step()).selected_action=='idle'
    await c.input(text='This is basically a test.',revision=1,prompt='',prompt_version=0,typing=False)


# --- stream ----------------------------------------------------------------------

async def test_stream_survives_session_restore(tmp_path):
    store=Store(tmp_path/'state.sqlite')
    c=Controller(store,source='fixture')
    await c.input(text='First chunk',revision=1,typing=True)
    await c.input(text='First chunk',revision=1,typing=False)
    before=c.stream.to_json()
    # The typing sample holds back the unfinished last word; the pause sample brings it in.
    assert [(e['text'],e['state']) for e in before['events']]==[('First','active'),('chunk','active'),('','paused')]
    restored=Controller(store,source='fixture',state=store.get_session(c.state['id']))
    # A restore keeps the stream but forgets the change time (it may be from another process).
    assert restored.stream.to_json()=={**before,'changed_at':None}
    await restored.input(text='First chunk and more',revision=2,typing=True)
    await restored.input(text='First chunk and more',revision=2,typing=False)
    after=restored.stream.to_json()
    assert after['restarts']==0
    assert [e['text'] for e in after['events']]==['First','chunk','','and','more','']


async def test_restored_session_without_stream_seeds_it_from_the_text(tmp_path):
    store=Store(tmp_path/'state.sqlite')
    c=Controller(store,source='fixture')
    await c.input(text='Old words',revision=1,typing=False)
    state=store.get_session(c.state['id']); state.pop('stream')
    restored=Controller(store,source='fixture',state=state)
    assert restored.stream.to_json()['text']=='Old words'


async def test_executed_actions_and_tool_results_feed_the_stream(tmp_path):
    c=setup(tmp_path)
    await c.input(text='Underline filler words\num hello',revision=1,typing=False)
    await c.step()
    effect=c.state['effects'][0]
    await c.ack(effect['id'],EffectAck(applied=True,resulting_revision=1))
    await c.input(text="Underline filler words\num hello. I can't remember when Apollo 11 landed",revision=2,typing=False)
    await c.step()
    await asyncio.gather(*c.tool_tasks)
    data=c.stream.to_json()
    assert [p['action'] for p in data['prior']]==[
        {'action':'mark','kind':'filler','style':'highlight','spans':['um']},
        {'action':'delegate','tool':'lookup','args':{'query':'What year did Apollo 11 land on the Moon?'}},
    ]
    tool=c.state['snapshot']['tools'][0]
    last=data['events'][-1]
    assert (last['source'],last['tool_id'],last['status'])==('tool','lookup_0','lookup_ready')
    assert 'July 20, 1969' in last['text']
    assert c.state['stream']==data
    await c.step()  # integrate the held fact
    assert c.state['decisions'][-1]['outcome']=='executed' and c.state['cards']
    assert c.stream.to_json()['prior'][-1]['action']=={'action':'integrate','text':'Apollo 11 landed on the Moon on July 20, 1969.','source':'lookup_0'}
    await c.close()


async def test_rejected_mark_is_not_recorded_in_the_stream(tmp_path):
    c=setup(tmp_path,FixedPolicy(Action(kind='mark',start=0,end=2,quote='um',category='filler')))
    await c.input(text='um hello',revision=1,typing=False)
    await c.step()
    await c.ack(c.state['effects'][0]['id'],EffectAck(applied=False,resulting_revision=1))
    assert c.stream.to_json()['prior']==[]


async def test_failed_lookup_is_a_failed_tool_event(tmp_path):
    class FailedSearch:
        async def search(self,t): return t.model_copy(update={'state':'failed','reason':'search unavailable'})
    c=Controller(Store(tmp_path/'state.sqlite'),policy=FixedPolicy(Action(kind='delegate',query='a fact')),search=FailedSearch())
    await c.input(text='missing fact',revision=1,typing=False)
    await c.step()
    await asyncio.gather(*c.tool_tasks)
    last=c.stream.to_json()['events'][-1]
    assert (last['source'],last['tool_id'],last['status'],last['text'])==('tool','lookup_0','lookup_failed','search unavailable')
    await c.close()


# --- trained path ------------------------------------------------------------------

def test_tinker_source_builds_the_trained_policy(tmp_path):
    c=Controller(Store(tmp_path/'state.sqlite'),source='tinker')
    assert isinstance(c.policy,TrainedPolicy)
    assert isinstance(c.policy.transport,TrainedTransport)


async def test_trained_policy_reads_the_fitted_stream(tmp_path):
    policy=StreamPolicy(transport=FitTransport())
    c=setup(tmp_path,policy,'tinker')
    await c.input(text='hello there',revision=1,typing=False)
    await c.step()
    assert policy.transport.prepared==1
    assert len(policy.seen)==1
    assert policy.seen[0]==c.stream.render(10**9)[0]
    assert '<current_text>\nhello there\n</current_text>' in policy.seen[0]


async def test_trained_style_policy_without_a_transport_gets_the_rendered_stream(tmp_path):
    policy=StreamPolicy()
    c=setup(tmp_path,policy,'tinker')
    await c.input(text='hello there',revision=1,typing=False)
    await c.step()
    assert policy.seen==[c.stream.render(10**9)[0]]


async def test_truncated_stream_is_recorded(tmp_path):
    policy=StreamPolicy(transport=FitTransport(dropped=True))
    c=setup(tmp_path,policy,'tinker')
    await c.input(text='hello there',revision=1,typing=False)
    await c.step()
    recorded=c.state['decisions'][-1]
    assert recorded['outcome']=='executed'
    assert 'truncated' in recorded['reason']
    kinds=[e['kind'] for e in c.store.events_after(c.state['id'],0)]
    assert 'stream-truncated' in kinds


async def test_text_that_can_never_fit_is_a_visible_failure_without_a_paid_call(tmp_path):
    transport=FitTransport(too_long=True)
    c=setup(tmp_path,TrainedPolicy(transport),'tinker')
    await c.input(text='hello there',revision=1,typing=False)
    decision=await c.step()
    assert transport.scored==0
    assert decision.outcome=='failed' and decision.action is None
    assert 'current text alone exceeds' in decision.reason
    assert c.state['status']==decision.reason


async def test_prepare_failure_is_visible_and_key_free(tmp_path,monkeypatch):
    monkeypatch.setenv('TINKER_API_KEY','tml-supersecret')
    class Failing(FitTransport):
        async def prepare(self): raise RuntimeError('tml-supersecret leaked')
    c=setup(tmp_path,StreamPolicy(transport=Failing()),'tinker')
    await c.input(text='hello there',revision=1,typing=False)
    decision=await c.step()
    assert decision.outcome=='failed' and 'supersecret' not in decision.reason


# --- review fix round 1 ------------------------------------------------------------

from app.contracts import Source, Tool

HELD_TEXT='What is the capital of Egypt? I forget.'


def add_tool(c,state='ready',context_text='capital of Egypt'):
    tool=Tool(query='capital of Egypt',state=state,context_revision=1,context_text=context_text,
              sources=[Source(id='src',title='Egypt',url='https://example.com/egypt',excerpt='capital of Egypt: Cairo')])
    c.state['snapshot']['tools'].append(tool.model_dump())
    return tool


def integrate(tool,text='The capital of Egypt is Cairo.',source_id='src'):
    return Action(kind='integrate',destination='card',lookup_id=tool.id,source_id=source_id,text=text)


async def test_paraphrased_integrate_is_accepted_on_the_trained_path(tmp_path):
    policy=StreamPolicy()
    c=setup(tmp_path,policy,'tinker')
    await c.input(text=HELD_TEXT,revision=1,typing=False)
    tool=add_tool(c); policy.action=integrate(tool)
    await c.step()
    assert c.state['decisions'][-1]['outcome']=='executed'
    card=c.state['cards'][-1]
    assert card['text']=='The capital of Egypt is Cairo.'
    assert card['source']['url']=='https://example.com/egypt'


@pytest.mark.parametrize('case',['pending','stale','unknown_source','too_long','blank'])
async def test_trained_integrate_still_needs_a_ready_current_lookup(tmp_path,case):
    policy=StreamPolicy()
    c=setup(tmp_path,policy,'tinker')
    await c.input(text=HELD_TEXT,revision=1,typing=False)
    tool=add_tool(c,state='pending' if case=='pending' else 'ready',context_text='gone from the text' if case=='stale' else 'capital of Egypt')
    policy.action=integrate(tool,source_id='other' if case=='unknown_source' else 'src',
                            text='x'*301 if case=='too_long' else '   ' if case=='blank' else 'The capital of Egypt is Cairo.')
    await c.step()
    assert c.state['decisions'][-1]['outcome']=='blocked'
    assert not c.state['cards']


async def test_fixture_integrate_still_requires_verbatim_evidence(tmp_path):
    c=setup(tmp_path,FixedPolicy(Action(kind='idle')))
    await c.input(text=HELD_TEXT,revision=1,typing=False)
    tool=add_tool(c); c.policy.action=integrate(tool)
    await c.step()
    assert c.state['decisions'][-1]['outcome']=='blocked'
    assert not c.state['cards']


async def test_trained_model_echoing_lookup_0_resolves_to_the_real_tool(tmp_path):
    import math
    from app.contracts import ACTIONS
    class Transport(FitTransport):
        async def score_names(self,prefix):
            return [math.log(.9) if a=='integrate' else math.log(.02) for a in ACTIONS]
        async def complete(self,prefix,name):
            return '{"action": "integrate", "text": "The capital of Egypt is Cairo.", "source": "lookup_0"}'
    c=setup(tmp_path,TrainedPolicy(Transport()),'tinker')
    await c.input(text=HELD_TEXT,revision=1,typing=False)
    tool=add_tool(c)
    assert tool.id!='lookup_0'
    await c.step()
    recorded=c.state['decisions'][-1]
    assert recorded['outcome']=='executed' and recorded['action']['lookup_id']==tool.id
    assert c.state['cards'][-1]['source']['id']=='src'
    assert c.stream.to_json()['prior'][-1]['action']['source']=='lookup_0'


async def marked(tmp_path,text,start,end,quote):
    c=setup(tmp_path,FixedPolicy(Action(kind='mark',start=start,end=end,quote=quote,category='filler')))
    await c.input(text=text,revision=1,typing=False)
    await c.step()
    await c.ack(c.state['effects'][0]['id'],EffectAck(applied=True,resulting_revision=1))
    return c


async def test_mark_shifts_when_text_is_inserted_before_it(tmp_path):
    c=await marked(tmp_path,'so um ok',3,5,'um')
    await c.input(text='well so um ok',revision=2,typing=True)
    assert [(m['start'],m['end'],m['quote']) for m in c.state['snapshot']['marks']]==[(8,10,'um')]


async def test_mark_shifts_in_utf16_units_after_an_emoji_insertion(tmp_path):
    c=await marked(tmp_path,'so um ok',3,5,'um')
    await c.input(text='😀 so um ok',revision=2,typing=True)
    assert [(m['start'],m['end']) for m in c.state['snapshot']['marks']]==[(6,8)]


async def test_mark_before_the_edit_is_kept_in_place(tmp_path):
    c=await marked(tmp_path,'so um ok',3,5,'um')
    await c.input(text='so um okay then',revision=2,typing=True)
    assert [(m['start'],m['end']) for m in c.state['snapshot']['marks']]==[(3,5)]


async def test_mark_overlapping_the_edit_is_dropped(tmp_path):
    c=await marked(tmp_path,'so um ok',3,5,'um')
    await c.input(text='so uhm ok',revision=2,typing=True)
    assert c.state['snapshot']['marks']==[]


async def test_shifted_mark_prevents_a_duplicate_effect(tmp_path):
    c=await marked(tmp_path,'so um ok',3,5,'um')
    await c.input(text='well so um ok',revision=2,typing=False)
    c.policy.action=Action(kind='mark',start=8,end=10,quote='um',category='filler')
    await c.step()
    assert c.state['decisions'][-1]['outcome']=='skipped'
    assert not c.state['effects']


# --- sampled snapshots become whole-word stream events; restarts, key-free reasons ------

from app.model_schema import Event, current_text


class Clock:
    def __init__(self): self.t=1000.0
    def __call__(self): return self.t


async def type_chars(c,clock,text,rev,base='',step=.15):
    """Per-keystroke input events with typing=True, from `base` to `text` (shrinking if needed)."""
    states=[base[:i] for i in range(len(base)-1,-1,-1) if not text.startswith(base[:i+1])] if not text.startswith(base) else []
    keep=len(states[-1]) if states else len(base)
    states+=[text[:i] for i in range(keep+1,len(text)+1)]
    for value in states:
        clock.t+=step; rev+=1
        await c.input(text=value,revision=rev,typing=True)
    return rev


async def pause(c,clock,rev,quiet=1.8):
    clock.t+=quiet
    await c.input(text=c.state['snapshot']['text'],revision=rev,typing=False)


def events_of(c):
    return c.stream.to_json()['events']


async def sampled_typing(c,clock,text,key=.15):
    """Type `text` one key every `key` s, sampled as the page does (contract.py): first at
    350 ms, then every 650 ms while typing, then the pause sample 1.8 s after the last key."""
    from app.contract import SAMPLE_FIRST_MS,SAMPLE_TYPING_MS,SAMPLE_PAUSE_MS
    last=(len(text)-1)*key
    pause_at=last+SAMPLE_PAUSE_MS/1000
    ticks=[]
    t=SAMPLE_FIRST_MS/1000
    while t<pause_at:  # the tick keeps running until the pause; it sends only after edits
        ticks.append(t); t+=SAMPLE_TYPING_MS/1000
    start,rev=clock.t,c.state['snapshot']['revision']
    for t in ticks:
        clock.t=start+t
        value=text[:int(round(t/key,9))+1]
        if value!=c.state['snapshot']['text']:
            rev+=1; await c.input(text=value,revision=rev,typing=True)
    clock.t=start+pause_at
    if text!=c.state['snapshot']['text']:
        rev+=1
    await c.input(text=text,revision=rev,typing=False)
    return rev


async def test_sampled_typing_becomes_whole_word_chunks(tmp_path):
    clock=Clock(); c=setup(tmp_path,clock=clock)
    text='The quick brown fox jumps over the lazy dog today.'
    start=clock.t
    await sampled_typing(c,clock,text,key=.06)  # a quick typist: several words per sample
    events=events_of(c)
    assert not any(e['revised'] for e in events)
    active=[e for e in events if e['source']=='user' and e['state']=='active']
    assert 1<len(active)<len(text.split())  # several words per chunk, never a partial word
    assert ' '.join(e['text'] for e in active)==' '.join(text.split())
    assert [e['state'] for e in events].count('paused')==1 and events[-1]['state']=='paused'
    assert events[-1]['t_ms']>=1000  # the pause carries the quiet time
    assert sum(e['t_ms'] for e in events)==round((clock.t-start-.35)*1000)  # stamped at sample times
    assert current_text([Event(**e) for e in events])==text


async def test_step_mid_word_sees_whole_words_and_the_word_lands_at_the_pause(tmp_path):
    # Ruling: Step reads the stream as of the last sample and never flushes the unfinished word.
    clock=Clock(); policy=StreamPolicy(); c=setup(tmp_path,policy,'tinker',clock)
    await drive(c,clock,[('type','Hello there wor'),('step',None),('type','Hello there world'),('step',None),('pause',None)])
    assert [shows(s,'Hello there') for s in policy.seen]==[True,True]
    assert [(e['text'],e['state'],e['revised']) for e in events_of(c)]==[
        ('Hello there','active',False),('world','active',False),('','paused',False)]


async def test_backspace_burst_in_the_last_chunk_is_one_revision(tmp_path):
    clock=Clock(); c=setup(tmp_path,clock=clock)
    await drive(c,clock,[('type','alpha beta gam'),('pause',None),('type','alpha beta ga'),('type','alpha beta g'),
                         ('type','alpha beta gre'),('pause',None)])
    events=events_of(c)
    assert [e['revised'] for e in events].count(True)==1
    assert user_chunks(c)==[('alpha beta',False),('gam',False),('gre',True)]
    assert c.stream.restarts==0


async def test_step_on_a_single_unfinished_word_makes_no_policy_call(tmp_path):
    clock=Clock(); policy=StreamPolicy(transport=FitTransport()); c=setup(tmp_path,policy,'tinker',clock)
    await type_chars(c,clock,'Hel',0)
    decision=await c.step()
    assert policy.seen==[]
    assert decision.selected_action=='idle' and decision.reason=='Waiting for a complete word'
    assert c.state['status']=='Waiting for a complete word'


async def test_restart_is_published_to_the_audit_trail(tmp_path):
    # A single-chunk edit ("Alpha" -> "Zeta" with one chunk) is a revision, not a
    # restart, so the edit is placed outside the latest chunk.
    clock=Clock(); c=setup(tmp_path,clock=clock)
    rev=0
    for text in ('Alpha beta gamma.','Alpha beta gamma. Delta epsilon.','Zeta beta gamma. Delta epsilon.'):
        rev+=1; clock.t+=.2
        await c.input(text=text,revision=rev,typing=True)
        await pause(c,clock,rev)
    rows=[e for e in c.store.events_after(c.state['id'],0) if e['kind']=='stream-restarted']
    assert len(rows)==1
    assert rows[0]['payload']=={'reason':'Edit outside the latest chunk; stream restarted from the full text'}
    assert c.state['stream']['restarts']==1


async def test_validation_error_reason_never_echoes_the_provider_payload(tmp_path):
    class Leaky(FitTransport):
        async def score_names(self,prefix):
            Action.model_validate({'kind':'SECRET-PAYLOAD'})
    c=setup(tmp_path,TrainedPolicy(Leaky()),'tinker')
    await c.input(text='hello there',revision=1,typing=False)
    decision=await c.step()
    assert decision.outcome=='failed'
    assert 'SECRET-PAYLOAD' not in decision.reason
    assert decision.reason.endswith('scoring or completion unavailable')


# --- Step reads the stream as of the last sample; it never flushes or shrinks it ---------

async def drive(c,clock,steps):
    """('type', text) | ('pause', None) | ('step', None), 0.3 s apart; a pause adds 1.8 s of quiet."""
    rev=c.state['snapshot']['revision']
    for kind,value in steps:
        clock.t+=.3
        if kind=='type':
            rev+=1; await c.input(text=value,revision=rev,typing=True)
        elif kind=='pause':
            await pause(c,clock,rev)
        else:
            await c.step()


def restarted_rows(c):
    return [e for e in c.store.events_after(c.state['id'],0) if e['kind']=='stream-restarted']


def user_chunks(c):
    return [(e['text'],e['revised']) for e in events_of(c) if e['source']=='user' and e['state']=='active']


async def test_step_while_finishing_a_word_after_a_pause_does_not_restart_the_stream(tmp_path):
    clock=Clock(); policy=StreamPolicy(); c=setup(tmp_path,policy,'tinker',clock)
    await drive(c,clock,[('type','Alpha beta gamma'),('pause',None),('type','Alpha beta gamma wor'),('pause',None),
                         ('type','Alpha beta gamma worl'),('step',None),('type','Alpha beta gamma world'),('pause',None)])
    assert shows(policy.seen[0],'Alpha beta gamma wor')  # the held-back "worl" never shrinks the stream
    assert c.stream.restarts==0 and not restarted_rows(c)
    assert user_chunks(c)==[('Alpha beta',False),('gamma',False),('wor',False),('world',True)]


async def test_step_after_punctuation_does_not_record_a_spurious_deletion(tmp_path):
    clock=Clock(); c=setup(tmp_path,StreamPolicy(),'tinker',clock)
    await drive(c,clock,[('type','Hello there'),('pause',None),('type','Hello there,'),('step',None),
                         ('type','Hello there, friend'),('pause',None)])
    chunks=user_chunks(c)
    assert ('Hello',True) not in chunks
    assert chunks==[('Hello',False),('there',False),('there,',True),('friend',False)]
    assert c.stream.restarts==0


async def test_step_mid_backspace_burst_still_gives_one_revision(tmp_path):
    clock=Clock(); c=setup(tmp_path,StreamPolicy(),'tinker',clock)
    await drive(c,clock,[('type','alpha beta gamma'),('pause',None),('type','alpha beta gam'),('step',None),
                         ('type','alpha beta green'),('pause',None)])
    assert user_chunks(c)==[('alpha beta',False),('gamma',False),('green',True)]


async def test_clearing_the_box_names_its_own_restart_reason(tmp_path):
    clock=Clock(); c=setup(tmp_path,clock=clock)
    await drive(c,clock,[('type','Hello there'),('pause',None),('type',''),('pause',None)])
    assert [r['payload']['reason'] for r in restarted_rows(c)]==['Box cleared; stream restarted']


async def test_events_carry_their_sample_times(tmp_path):
    clock=Clock(); c=setup(tmp_path,clock=clock)
    await sample(c,clock,'alpha beta ga',dt=.35)
    await sample(c,clock,'alpha beta gamma de')
    await sample(c,clock,'alpha beta gamma delta ')
    await sample(c,clock,'alpha beta gamma delta ',typing=False,dt=1.8)
    assert [(e['text'],e['t_ms']) for e in events_of(c)]==[('alpha beta',0),('gamma',650),('delta',650),('',1800)]


async def test_mid_text_edit_while_typing_holds_the_last_word_until_the_pause(tmp_path):
    # Whole words only: while typing, the sampled text's last word is held back even when
    # the edit is earlier in the chunk; the pause sample brings it back without a restart.
    clock=Clock(); policy=StreamPolicy(); c=setup(tmp_path,policy,'tinker',clock)
    await sample(c,clock,'alpha beta gamma',typing=False)  # one chunk, then a pause
    await drive(c,clock,[('type','alpha bxta gamma'),('step',None)])
    assert shows(policy.seen[0],'alpha bxta')
    await drive(c,clock,[('pause',None)])
    assert user_chunks(c)==[('alpha beta gamma',False),('alpha bxta',True),('gamma',False)]
    assert current_text([Event(**e) for e in events_of(c)])=='alpha bxta gamma'
    assert c.stream.restarts==0


async def test_edit_in_an_earlier_chunk_restarts_from_the_whole_word_text(tmp_path):
    clock=Clock(); c=setup(tmp_path,StreamPolicy(),'tinker',clock)
    await drive(c,clock,[('type','one two three'),('pause',None),('type','one two three four five six'),('pause',None),
                         ('type','onx two three four five six'),('step',None)])
    # An edit outside the latest chunk restarts by design, from every whole word of the text.
    assert c.stream.restarts==1 and len(restarted_rows(c))==1
    assert user_chunks(c)==[('onx two three four five',False)]
    await drive(c,clock,[('pause',None)])
    assert user_chunks(c)==[('onx two three four five',False),('six',False)]
    assert current_text([Event(**e) for e in events_of(c)])=='onx two three four five six'
    assert c.stream.restarts==1


# --- live marks survive later typing ------------------------------------------------

class GatedPolicy:
    """Fixture-style: decides on the snapshot it was given, but returns only when released."""
    def __init__(self,action):
        self.action=action; self.started=asyncio.Event(); self.release=asyncio.Event()
    async def decide(self,s):
        self.started.set(); await self.release.wait()
        return Decision(snapshot=s,selected_action=self.action.kind,action=self.action)


async def decide_then(c,policy,*inputs):
    """Start a Step, apply `inputs` (kwargs for input()) while the policy works, then finish."""
    job=asyncio.create_task(c.step()); await policy.started.wait()
    for kwargs in inputs:
        await c.input(**kwargs)
    policy.release.set()
    return await job


UM=Action(kind='mark',start=3,end=5,quote='um',category='filler')  # in 'so um ok'


async def test_stale_mark_is_relocated_into_the_current_text(tmp_path):
    policy=GatedPolicy(UM); c=setup(tmp_path,policy)
    await c.input(text='so um ok',revision=1,typing=False)
    await decide_then(c,policy,dict(text='😀 well so um ok and more',revision=2,typing=True))
    recorded=c.state['decisions'][-1]
    assert recorded['outcome']=='waiting'
    effect=c.state['effects'][0]
    assert effect['revision']==2
    assert (effect['action']['start'],effect['action']['end'],effect['action']['quote'])==(11,13,'um')
    assert recorded['action']['start']==11


async def test_stale_mark_is_blocked_when_the_word_was_deleted(tmp_path):
    policy=GatedPolicy(UM); c=setup(tmp_path,policy)
    await c.input(text='so um ok',revision=1,typing=False)
    await decide_then(c,policy,dict(text='so ok',revision=2,typing=True))
    recorded=c.state['decisions'][-1]
    assert recorded['outcome']=='blocked' and recorded['reason']=='Marked word is no longer in the text'
    assert not c.state['effects']


async def test_stale_mark_is_blocked_when_the_generation_changed(tmp_path):
    policy=GatedPolicy(UM); c=setup(tmp_path,policy)
    await c.input(text='so um ok',revision=1,typing=False)
    job=asyncio.create_task(c.step()); await policy.started.wait()
    await c.input(text='so um ok more',revision=2,typing=True)
    await c.set_mode('paused')  # bumps the generation
    policy.release.set(); await job
    assert c.state['decisions'][-1]['outcome']=='blocked'
    assert 'changed' in c.state['decisions'][-1]['reason']
    assert not c.state['effects']


async def test_stale_non_mark_action_is_still_blocked(tmp_path):
    policy=GatedPolicy(Action(kind='respond',text='An answer.')); c=setup(tmp_path,policy)
    await c.input(text='so um ok',revision=1,typing=False)
    await decide_then(c,policy,dict(text='so um ok more',revision=2,typing=False))
    assert c.state['decisions'][-1]['outcome']=='blocked'
    assert c.state['decisions'][-1]['reason']=='State changed while the model was working'
    assert not c.state['cards']


async def test_mark_ack_with_an_advanced_revision_is_accepted(tmp_path):
    c=setup(tmp_path,FixedPolicy(UM))
    await c.input(text='so um ok',revision=1,typing=False)
    await c.step()
    effect=c.state['effects'][0]
    await c.ack(effect['id'],EffectAck(applied=True,resulting_revision=3))
    assert c.state['decisions'][-1]['outcome']=='executed'
    assert [(m['start'],m['quote']) for m in c.state['snapshot']['marks']]==[(3,'um')]


async def test_stale_mark_skips_marked_and_undone_occurrences(tmp_path):
    # Text 'um so um ok um': occurrences at 0, 6 and 12. The first is marked, the second undone.
    c=setup(tmp_path,FixedPolicy(Action(kind='mark',start=0,end=2,quote='um',category='filler')))
    await c.input(text='um so um ok um',revision=1,typing=False,undo_suppressions=[dict(start=6,end=8,quote='um',prompt_version=0)])
    await c.step()
    await c.ack(c.state['effects'][0]['id'],EffectAck(applied=True,resulting_revision=1))
    policy=GatedPolicy(Action(kind='mark',start=6,end=8,quote='um',category='filler')); c.policy=policy
    await decide_then(c,policy,dict(text='um so um ok um!',revision=2,typing=True,undo_suppressions=[dict(start=6,end=8,quote='um',prompt_version=0)]))
    assert [e['action']['start'] for e in c.state['effects']]==[12]
    # Every occurrence taken: blocked, never a second mark on the same word.
    await c.ack(c.state['effects'][0]['id'],EffectAck(applied=True,resulting_revision=2))
    policy=GatedPolicy(Action(kind='mark',start=0,end=2,quote='um',category='filler')); c.policy=policy
    await decide_then(c,policy,dict(text='um so um ok um!!',revision=3,typing=True,undo_suppressions=[dict(start=6,end=8,quote='um',prompt_version=0)]))
    assert c.state['decisions'][-1]['outcome']=='blocked'
    assert sorted(m['start'] for m in c.state['snapshot']['marks'])==[0,12]
    assert not c.state['effects']


async def test_pending_mark_effect_rides_through_later_typing(tmp_path):
    c=setup(tmp_path,FixedPolicy(UM))
    await c.input(text='so um ok',revision=1,typing=False)
    await c.step()
    await c.input(text='well so um ok',revision=2,typing=True)  # typed before the editor applied it
    effect=c.state['effects'][0]
    assert (effect['action']['start'],effect['action']['end'])==(8,10)
    await c.ack(effect['id'],EffectAck(applied=True,resulting_revision=2))
    assert c.state['decisions'][-1]['outcome']=='executed'
    assert [(m['start'],m['end']) for m in c.state['snapshot']['marks']]==[(8,10)]


async def test_pending_mark_effect_is_dropped_when_the_edit_touches_it(tmp_path):
    c=setup(tmp_path,FixedPolicy(UM))
    await c.input(text='so um ok',revision=1,typing=False)
    await c.step()
    await c.input(text='so uhm ok',revision=2,typing=True)
    assert not c.state['effects']
    assert c.state['decisions'][-1]['outcome']=='blocked'


# --- input contract v2: decisions triggered by stream events ----------------------

import time
from app.trained_policy import PROMPT_TOKEN_CAP, PromptTooLong


class RecordingPolicy:
    """Trained-style fake: records the stream_text of every call and how many run at once.

    While `gate` is clear each call waits for it; set it and every call returns at once.
    """
    def __init__(self,transport=None,gated=False):
        self.seen=[]; self.in_flight=0; self.max_in_flight=0
        self.started=asyncio.Event(); self.gate=asyncio.Event()
        self.action=Action(kind='idle')
        if not gated:
            self.gate.set()
        if transport is not None:
            self.transport=transport
    async def decide(self,s,stream_text):
        self.in_flight+=1; self.max_in_flight=max(self.max_in_flight,self.in_flight)
        self.seen.append(stream_text); self.started.set()
        try:
            await self.gate.wait()
        finally:
            self.in_flight-=1
        return Decision(snapshot=s,selected_action=self.action.kind,action=self.action,provenance='tinker')


async def live(tmp_path,policy,source='tinker'):
    clock=Clock(); c=setup(tmp_path,policy,source,clock)
    await c.set_mode('live'); await settle(c)
    return c,clock


async def settle(c,timeout=2):
    """Wait until no decision is pending or running (and no lookup is in flight)."""
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        await asyncio.sleep(0)
        if c.tool_tasks:
            await asyncio.gather(*list(c.tool_tasks)); continue
        if c.worker is not None and not c.worker.done():
            await asyncio.wait({c.worker},timeout=deadline-time.monotonic()); continue
        if not c.dirty:
            return
    raise AssertionError('controller did not settle')


async def sample(c,clock,text,typing=True,dt=.65):
    """One snapshot on the page's sampling clock (full text, typing flag)."""
    clock.t+=dt
    s=c.state['snapshot']
    await c.input(text=text,revision=s['revision']+(text!=s['text']),typing=typing)


def shows(stream_text,text):
    return f'<current_text>\n{text}\n</current_text>' in stream_text


async def test_unchanged_sample_triggers_no_decision(tmp_path):
    policy=RecordingPolicy(); c,clock=await live(tmp_path,policy)
    await sample(c,clock,'Hello there wo'); await settle(c)
    assert len(policy.seen)==1 and shows(policy.seen[0],'Hello there')
    decisions=len(c.state['decisions'])
    await sample(c,clock,'Hello there wor'); await settle(c)  # only the unfinished word grew
    rev=c.state['snapshot']['revision']
    await c.input(text='Hello there wor',revision=rev+1,typing=True); await settle(c)  # same text, new revision
    assert len(policy.seen)==1 and len(c.state['decisions'])==decisions
    await c.close()


async def test_each_new_chunk_event_triggers_a_decision(tmp_path):
    policy=RecordingPolicy(); c,clock=await live(tmp_path,policy)
    for text in ('The quick brown fo','The quick brown fox jumps ov','The quick brown fox jumps over the la'):
        await sample(c,clock,text); await settle(c)
    assert len(policy.seen)==3
    assert [shows(s,t) for s,t in zip(policy.seen,('The quick brown','The quick brown fox jumps','The quick brown fox jumps over the'))]==[True]*3
    await c.close()


async def test_events_arriving_during_a_slow_decision_collapse_into_one_followup(tmp_path):
    policy=RecordingPolicy(gated=True); c,clock=await live(tmp_path,policy)
    await sample(c,clock,'one two thr')
    await asyncio.wait_for(policy.started.wait(),1)
    for text in ('one two three fo','one two three four fi','one two three four five si'):
        await sample(c,clock,text)
        await asyncio.sleep(.01)
    assert len(policy.seen)==1  # still deciding on the first chunk
    assert sum(e['source']=='user' and e['state']=='active' for e in events_of(c))==4
    policy.gate.set(); await settle(c)
    assert len(policy.seen)==2 and policy.max_in_flight==1
    assert shows(policy.seen[1],'one two three four five')
    for chunk in ('one two','three','four','five'):
        assert f'state=active revised=false>\n{chunk}\n</stream_event>' in policy.seen[1]
    await c.close()


async def test_pause_sample_triggers_a_decision(tmp_path):
    policy=RecordingPolicy(); c,clock=await live(tmp_path,policy)
    await sample(c,clock,'Hello there '); await settle(c)
    assert len(policy.seen)==1
    await sample(c,clock,'Hello there ',typing=False,dt=1.8); await settle(c)
    assert len(policy.seen)==2
    assert events_of(c)[-1]['state']=='paused' and events_of(c)[-1]['t_ms']==1800
    await sample(c,clock,'Hello there wo',dt=.35); await settle(c)  # an unfinished word: no event
    await sample(c,clock,'Hello there wo',typing=False,dt=1.8); await settle(c)  # the pause brings it in
    assert len(policy.seen)==3 and shows(policy.seen[2],'Hello there wo')
    await c.close()


async def test_tool_result_triggers_a_decision(tmp_path):
    class ReadySearch:
        async def search(self,t):
            return Tool.model_validate({**t.model_dump(),'state':'ready','sources':[
                dict(id='src',title='Egypt',url='https://example.com/egypt',excerpt='capital of Egypt: Cairo')]})
    policy=RecordingPolicy()
    policy.action=Action(kind='delegate',query='capital of Egypt')
    clock=Clock(); c=Controller(Store(tmp_path/'state.sqlite'),source='tinker',policy=policy,search=ReadySearch(),clock=clock)
    await c.set_mode('live'); await settle(c)
    await sample(c,clock,HELD_TEXT,typing=False,dt=1.8)
    await asyncio.wait_for(policy.started.wait(),1)
    policy.action=Action(kind='idle')
    await settle(c)
    assert len(policy.seen)==2
    assert 'lookup_ready' in policy.seen[1] and 'Cairo' in policy.seen[1]
    await c.close()


async def test_no_gap_between_back_to_back_decisions(tmp_path):
    policy=RecordingPolicy(); c,clock=await live(tmp_path,policy)
    started=time.monotonic()
    await sample(c,clock,'alpha beta ga'); await settle(c)
    await sample(c,clock,'alpha beta gamma delta ep'); await settle(c)
    assert len(policy.seen)==2
    assert time.monotonic()-started<.5
    await c.close()


async def test_decision_after_a_slow_one_starts_without_a_gap(tmp_path):
    policy=RecordingPolicy(gated=True); c,clock=await live(tmp_path,policy)
    await sample(c,clock,'alpha beta ga')
    await asyncio.wait_for(policy.started.wait(),1)
    await sample(c,clock,'alpha beta gamma delta ep')
    released=time.monotonic(); policy.gate.set(); await settle(c)
    assert len(policy.seen)==2 and time.monotonic()-released<.5
    await c.close()


async def test_fixture_source_decides_on_every_input_change(tmp_path):
    policy=CountingPolicy(); c,clock=await live(tmp_path,policy,'fixture')
    for text in ('He','Hel','Hell'):  # no whole word yet: the stream gets no event
        await sample(c,clock,text); await settle(c)
    assert policy.calls==3 and c.stream.text==''
    await c.close()


class CappedTransport(TrainedTransport):
    """The real fit loop with a fake tokenizer (two characters per token); no network."""
    def __init__(self):
        super().__init__(store=None); self.prefixes=[]
    async def prepare(self): pass
    def prefix(self,stream_text):
        tokens=list(range(len(stream_text)//2))
        if len(tokens)+1>PROMPT_TOKEN_CAP:
            raise PromptTooLong(len(tokens))
        self.prefixes.append(tokens)
        return tokens


async def test_large_paste_runs_a_decision_and_respects_the_cap(tmp_path):
    transport=CappedTransport(); policy=RecordingPolicy(transport=transport)
    c,clock=await live(tmp_path,policy)
    await sample(c,clock,'Underline filler words. '); await settle(c)
    paste='Underline filler words. '+' '.join(f'word{i}' for i in range(700))+' end.'
    await sample(c,clock,paste); await settle(c)
    assert len(policy.seen)==2
    assert len(policy.seen[1])//2+1<=PROMPT_TOKEN_CAP
    assert shows(policy.seen[1],c.stream.text) and len(c.stream.text.split())>=700
    recorded=c.state['decisions'][-1]
    assert recorded['outcome']=='executed' and 'truncated' in recorded['reason']
    await c.close()


async def test_large_paste_after_three_events_respects_the_cap(tmp_path):
    transport=CappedTransport(); policy=RecordingPolicy(transport=transport)
    c,clock=await live(tmp_path,policy)
    await sample(c,clock,'Underline filler words. '); await settle(c)
    # The first three events are pinned, so the paste must land after them to be droppable.
    await sample(c,clock,'Underline filler words. Then more. '); await settle(c)
    await sample(c,clock,'Underline filler words. Then more. And more. '); await settle(c)
    paste='Underline filler words. Then more. And more. '+' '.join(f'word{i}' for i in range(500))+' end.'
    await sample(c,clock,paste); await settle(c)
    assert len(policy.seen)==4
    assert len(policy.seen[-1])//2+1<=PROMPT_TOKEN_CAP
    assert shows(policy.seen[-1],c.stream.text) and len(c.stream.text.split())>=500
    recorded=c.state['decisions'][-1]
    assert recorded['outcome']=='executed' and 'truncated' in recorded['reason']
    await c.close()


async def test_pause_that_brings_in_the_held_word_carries_the_quiet_time(tmp_path):
    clock=Clock(); c=setup(tmp_path,StreamPolicy(),'tinker',clock)
    await sampled_typing(c,clock,'hello world')  # last key 1.5 s; samples .35/1.0/1.65; pause 3.3
    assert [(e['text'],e['state'],e['t_ms']) for e in events_of(c)]==[
        ('hello','active',0),('world','active',650),('','paused',1650)]


async def test_failed_lookup_triggers_a_decision(tmp_path):
    class FailedSearch:
        async def search(self,t): return t.model_copy(update={'state':'failed','reason':'search unavailable'})
    policy=RecordingPolicy()
    policy.action=Action(kind='delegate',query='capital of Egypt')
    clock=Clock(); c=Controller(Store(tmp_path/'state.sqlite'),source='tinker',policy=policy,search=FailedSearch(),clock=clock)
    await c.set_mode('live'); await settle(c)
    await sample(c,clock,HELD_TEXT,typing=False,dt=1.8)
    await asyncio.wait_for(policy.started.wait(),1)
    policy.action=Action(kind='idle')
    await settle(c)
    assert len(policy.seen)==2
    assert 'status=lookup_failed' in policy.seen[1] and 'search unavailable' in policy.seen[1]
    await c.close()


async def test_clearing_the_box_in_live_runs_one_empty_decision(tmp_path):
    policy=RecordingPolicy(); c,clock=await live(tmp_path,policy)
    await sample(c,clock,'Hello there '); await sample(c,clock,'Hello there ',typing=False,dt=1.8); await settle(c)
    seen,decisions=len(policy.seen),len(c.state['decisions'])
    await sample(c,clock,'',dt=.35); await settle(c)  # a typing sample that only shrinks waits for the pause
    await sample(c,clock,'',typing=False,dt=1.8); await settle(c)
    assert len(policy.seen)==seen  # no model call
    assert len(c.state['decisions'])==decisions+1
    assert c.state['decisions'][-1]['reason']=='Nothing to read yet'
    assert c.state['status']=='Nothing to read yet'
    await c.close()


# --- multi-span marks -------------------------------------------------------------

def two_marks(text='um so uh'):
    return [Action(kind='mark',start=0,end=2,quote='um',category='filler'),
            Action(kind='mark',start=6,end=8,quote='uh',category='filler')]


class MultiPolicy:
    def __init__(self,actions): self.actions=actions
    async def decide(self,s):
        return Decision(snapshot=s,selected_action='mark',action=self.actions[0],actions=self.actions)


def prior_lines(c):
    return [p['action'] for p in c.stream.to_json()['prior']]


async def test_two_span_decision_records_one_v2_line_after_both_acks(tmp_path):
    c=setup(tmp_path,MultiPolicy(two_marks()))
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    assert len(c.state['effects'])==2
    first,second=[e['id'] for e in c.state['effects']]
    await c.ack(first,EffectAck(applied=True,resulting_revision=1))
    assert prior_lines(c)==[]
    await c.ack(second,EffectAck(applied=True,resulting_revision=1))
    assert prior_lines(c)==[{'action':'mark','kind':'filler','spans':['um','uh'],'style':'highlight'}]
    assert list(prior_lines(c)[0])==['action','kind','spans','style']
    assert len(c.state['snapshot']['marks'])==2


async def test_v1_session_renders_the_same_marks_as_single_span_lines(tmp_path):
    store=Store(tmp_path/'state.sqlite')
    c=Controller(store,source='fixture',policy=MultiPolicy(two_marks()),prompt_version='v1')
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    for e in list(c.state['effects']):
        await c.ack(e['id'],EffectAck(applied=True,resulting_revision=1))
    text,_=c.stream.render(10**9,version=c.prompt_version)
    assert text.count('<assistant_action')==2
    assert '"span": "um"' in text and '"span": "uh"' in text and '"spans"' not in text
    c2=Controller(store,source='fixture',policy=MultiPolicy(two_marks()),prompt_version='v2')
    assert c2.prompt_version=='v2'


async def test_only_acknowledged_spans_are_recorded(tmp_path):
    c=setup(tmp_path,MultiPolicy(two_marks()))
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    first,second=[e['id'] for e in c.state['effects']]
    await c.ack(first,EffectAck(applied=False,resulting_revision=1))
    await c.ack(second,EffectAck(applied=True,resulting_revision=1))
    assert prior_lines(c)==[{'action':'mark','kind':'filler','spans':['uh'],'style':'highlight'}]


async def test_no_acknowledged_span_records_nothing(tmp_path):
    c=setup(tmp_path,MultiPolicy(two_marks()))
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    for e in list(c.state['effects']):
        await c.ack(e['id'],EffectAck(applied=False,resulting_revision=1))
    assert prior_lines(c)==[]


async def test_invalid_span_in_a_decision_is_dropped_others_apply(tmp_path):
    actions=[Action(kind='mark',start=0,end=2,quote='um',category='filler'),
             Action(kind='mark',start=6,end=8,quote='xx',category='filler')]
    c=setup(tmp_path,MultiPolicy(actions))
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    assert len(c.state['effects'])==1


async def test_stale_text_relocates_all_marks_and_drops_a_vanished_one(tmp_path):
    class Slow(MultiPolicy):
        def __init__(self,actions): super().__init__(actions); self.started=asyncio.Event(); self.release=asyncio.Event()
        async def decide(self,s):
            self.started.set(); await self.release.wait()
            return await super().decide(s)
    policy=Slow(two_marks())
    c=setup(tmp_path,policy)
    await c.input(text='um so uh',revision=1,typing=False)
    task=asyncio.create_task(c.step())
    await policy.started.wait()
    await c.input(text='well um so uh',revision=2,typing=False)
    policy.release.set()
    await task
    assert sorted((e['action']['start'],e['action']['quote']) for e in c.state['effects'])==[(5,'um'),(11,'uh')]


async def test_stale_text_with_a_span_gone_applies_the_rest(tmp_path):
    class Slow(MultiPolicy):
        def __init__(self,actions): super().__init__(actions); self.started=asyncio.Event(); self.release=asyncio.Event()
        async def decide(self,s):
            self.started.set(); await self.release.wait()
            return await super().decide(s)
    policy=Slow(two_marks())
    c=setup(tmp_path,policy)
    await c.input(text='um so uh',revision=1,typing=False)
    task=asyncio.create_task(c.step())
    await policy.started.wait()
    await c.input(text='um so',revision=2,typing=False)
    policy.release.set()
    await task
    assert [e['action']['quote'] for e in c.state['effects']]==['um']


def test_model_action_mark_uses_spans_form():
    from app.controller import model_action
    a=Action(kind='mark',start=0,end=2,quote='um',category='filler')
    assert model_action(a,[])=={'action':'mark','kind':'filler','spans':['um'],'style':'highlight'}


def test_prompt_version_comes_from_the_environment(monkeypatch,tmp_path):
    from app.main import create_app,prompt_version_from_env
    monkeypatch.delenv('TINKER_PROMPT_VERSION',raising=False)
    assert prompt_version_from_env()=='v1'
    monkeypatch.setenv('TINKER_PROMPT_VERSION','v2')
    assert prompt_version_from_env()=='v2'
    monkeypatch.setenv('TINKER_PROMPT_VERSION','v9')
    with pytest.raises(ValueError):
        create_app(tmp_path/'s.sqlite')


def test_tinker_controller_passes_its_version_to_the_policy(tmp_path):
    c=Controller(Store(tmp_path/'state.sqlite'),source='tinker',prompt_version='v2')
    assert c.policy.prompt_version=='v2' and c.policy.transport.prompt_version=='v2'


# --- race and outcome carry-overs --------------------------------------------------

async def test_invalid_span_reason_is_recorded_on_the_decision(tmp_path):
    actions=[Action(kind='mark',start=0,end=2,quote='um',category='filler'),
             Action(kind='mark',start=6,end=8,quote='xx',category='filler')]
    c=setup(tmp_path,MultiPolicy(actions))
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    assert 'Dropped: Span no longer matches the current document' in c.state['decisions'][-1]['reason']


async def test_acks_arriving_out_of_order_record_spans_in_decision_order(tmp_path):
    c=setup(tmp_path,MultiPolicy(two_marks()))
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    first,second=[e['id'] for e in c.state['effects']]
    await c.ack(second,EffectAck(applied=True,resulting_revision=1))
    assert prior_lines(c)==[]
    await c.ack(first,EffectAck(applied=True,resulting_revision=1))
    assert prior_lines(c)==[{'action':'mark','kind':'filler','spans':['um','uh'],'style':'highlight'}]
    assert c.state['decisions'][-1]['outcome']=='executed'


@pytest.mark.parametrize('accepted_first',[True,False])
async def test_one_rejected_and_one_accepted_span_is_an_executed_decision(tmp_path,accepted_first):
    c=setup(tmp_path,MultiPolicy(two_marks()))
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    first,second=[e['id'] for e in c.state['effects']]
    acks=[(first,True),(second,False)] if accepted_first else [(second,False),(first,True)]
    for eid,ok in acks:
        await c.ack(eid,EffectAck(applied=ok,resulting_revision=1,reason='' if ok else 'Editor lost the range'))
    d=c.state['decisions'][-1]
    assert d['outcome']=='executed' and 'Dropped: Editor lost the range' in d['reason']
    assert prior_lines(c)==[{'action':'mark','kind':'filler','spans':['um'],'style':'highlight'}]


async def test_a_decision_with_every_span_rejected_is_blocked(tmp_path):
    c=setup(tmp_path,MultiPolicy(two_marks()))
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    for e in list(c.state['effects']):
        await c.ack(e['id'],EffectAck(applied=False,resulting_revision=1,reason='Editor lost the range'))
    d=c.state['decisions'][-1]
    assert d['outcome']=='blocked' and d['reason']=='Editor lost the range'


async def test_interleaved_decisions_record_each_their_own_line(tmp_path):
    policy=MultiPolicy(two_marks())
    c=setup(tmp_path,policy)
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    a_effects=[e['id'] for e in c.state['effects']]
    policy.actions=[Action(kind='mark',start=3,end=5,quote='so',category='word')]
    await c.step()
    b_effect=c.state['effects'][-1]['id']
    assert len(c.state['effects'])==3
    await c.ack(a_effects[0],EffectAck(applied=True,resulting_revision=1))
    await c.ack(b_effect,EffectAck(applied=True,resulting_revision=1))
    assert prior_lines(c)==[{'action':'mark','kind':'word','spans':['so'],'style':'highlight'}]
    await c.ack(a_effects[1],EffectAck(applied=True,resulting_revision=1))
    assert prior_lines(c)[1]=={'action':'mark','kind':'filler','spans':['um','uh'],'style':'highlight'}
    assert [d['outcome'] for d in c.state['decisions']]==['executed','executed']
    assert not c.pending_marks


async def test_invalidate_after_a_partial_ack_records_the_acked_span(tmp_path):
    c=setup(tmp_path,MultiPolicy(two_marks()))
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    first=c.state['effects'][0]['id']
    await c.ack(first,EffectAck(applied=True,resulting_revision=1))
    await c.set_mode('paused')  # invalidates the second effect
    assert prior_lines(c)==[{'action':'mark','kind':'filler','spans':['um'],'style':'highlight'}]
    d=c.state['decisions'][-1]
    assert d['outcome']=='executed' and 'Mode changed' in d['reason']
    assert c.state['effects']==[] and not c.pending_marks


async def test_invalidate_with_nothing_acked_blocks_the_decision(tmp_path):
    c=setup(tmp_path,MultiPolicy(two_marks()))
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    await c.set_mode('paused')
    d=c.state['decisions'][-1]
    assert prior_lines(c)==[] and d['outcome']=='blocked' and 'Mode changed' in d['reason']


async def test_carry_drop_after_a_partial_ack_records_the_acked_span(tmp_path):
    c=setup(tmp_path,MultiPolicy(two_marks()))
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    await c.ack(c.state['effects'][0]['id'],EffectAck(applied=True,resulting_revision=1))
    await c.input(text='um so xx',revision=2,typing=False)  # the edit touches the second span
    assert prior_lines(c)==[{'action':'mark','kind':'filler','spans':['um'],'style':'highlight'}]
    d=c.state['decisions'][-1]
    assert d['outcome']=='executed' and 'Document revised' in d['reason']
    assert not c.pending_marks


async def test_restart_after_a_partial_ack_records_the_acked_span(tmp_path):
    store=Store(tmp_path/'state.sqlite')
    c=Controller(store,source='fixture',policy=MultiPolicy(two_marks()))
    await c.input(text='um so uh',revision=1,typing=False)
    await c.step()
    await c.ack(c.state['effects'][0]['id'],EffectAck(applied=True,resulting_revision=1))
    assert prior_lines(c)==[]
    restored=Controller(store,source='fixture',policy=MultiPolicy(two_marks()),state=store.get_session(c.state['id']))
    assert prior_lines(restored)==[{'action':'mark','kind':'filler','spans':['um'],'style':'highlight'}]
    d=restored.state['decisions'][-1]
    assert d['outcome']=='executed' and 'Server restarted' in d['reason']
    assert len(restored.state['snapshot']['marks'])==1 and not restored.pending_marks


# --- follow-up decisions (D6) -------------------------------------------------------

from app.contract import FOLLOWUP_CAP

FU_TEXT='alpha beta gamma delta epsilon'


def word(text,w):
    i=text.index(w)
    return Action(kind='mark',start=i,end=i+len(w),quote=w,category='word')


class ScriptPolicy:
    """Trained-style fake: call i returns script[i] (idle afterwards); `hold_at` gates one call."""
    def __init__(self,script,hold_at=None):
        self.script=list(script); self.seen=[]; self.hold_at=hold_at
        self.started=asyncio.Event(); self.release=asyncio.Event()
    async def decide(self,s,stream_text):
        i=len(self.seen); self.seen.append(stream_text)
        if i==self.hold_at:
            self.started.set(); await self.release.wait()
        action=self.script[i] if i<len(self.script) else Action(kind='idle')
        return Decision(snapshot=s,selected_action=action.kind,action=action,provenance='tinker')


class HangingSearch:
    async def search(self,tool): await asyncio.Event().wait()


async def live_fu(tmp_path,policy,version='v2',text=FU_TEXT,search=None):
    clock=Clock()
    c=Controller(Store(tmp_path/'state.sqlite'),source='tinker',policy=policy,clock=clock,prompt_version=version,search=search)
    await c.set_mode('live'); await settle(c)
    await sample(c,clock,text,typing=False); await settle(c)
    return c,clock


async def ack_all(c,applied=True):
    for e in list(c.state['effects']):
        await c.ack(e['id'],EffectAck(applied=applied,resulting_revision=c.state['snapshot']['revision']))
    await settle(c)


def idle_decisions(c):
    return [d['selected_action'] for d in c.state['decisions']]


async def test_a_mark_is_followed_by_exactly_one_idle_followup(tmp_path):
    policy=ScriptPolicy([word(FU_TEXT,'alpha')])
    c,_=await live_fu(tmp_path,policy)
    assert len(policy.seen)==1 and c.followups_left==FOLLOWUP_CAP
    await ack_all(c)
    assert len(policy.seen)==2 and c.followups_left==FOLLOWUP_CAP-1
    # The prior-action line is the only difference between the two prompts.
    assert '"spans": ["alpha"]' in policy.seen[1] and '"spans"' not in policy.seen[0]
    assert policy.seen[1].replace(policy.seen[1][policy.seen[1].index('<assistant_action'):policy.seen[1].index('</assistant_action>')+len('</assistant_action>')]+'\n','')==policy.seen[0]
    await settle(c)
    assert len(policy.seen)==2


async def test_a_policy_that_keeps_marking_stops_after_the_cap(tmp_path):
    policy=ScriptPolicy([word(FU_TEXT,w) for w in ('alpha','beta','gamma','delta')])
    c,_=await live_fu(tmp_path,policy)
    for _ in range(4):
        await ack_all(c)
    assert len(policy.seen)==1+FOLLOWUP_CAP==3 and c.followups_left==0


async def test_a_new_typing_sample_resets_the_count(tmp_path):
    policy=ScriptPolicy([word(FU_TEXT,w) for w in ('alpha','beta','gamma','delta')])
    c,clock=await live_fu(tmp_path,policy)
    for _ in range(3):
        await ack_all(c)
    assert len(policy.seen)==3 and c.followups_left==0
    await sample(c,clock,FU_TEXT+' zeta',typing=False); await settle(c)
    assert c.followups_left==FOLLOWUP_CAP and len(policy.seen)==4  # the sample's own decision marked delta
    await ack_all(c)
    assert len(policy.seen)==5  # a follow-up is available again


async def test_a_tool_result_resets_the_count(tmp_path):
    c,_=await live_fu(tmp_path,ScriptPolicy([]))
    c.followups_left=0
    c._tool_result('lookup_0','capital: Cairo')
    assert c.followups_left==FOLLOWUP_CAP


async def test_a_stream_restart_resets_the_count(tmp_path):
    c,clock=await live_fu(tmp_path,ScriptPolicy([]),text='one two three')
    await sample(c,clock,'one two three four five six',typing=False)
    c.followups_left=0
    await sample(c,clock,'ONE two three four five six',typing=False)  # an edit before the latest chunk
    assert c.stream.restarts==1 and c.followups_left==FOLLOWUP_CAP


async def test_a_restored_session_starts_with_the_full_count(tmp_path):
    policy=ScriptPolicy([word(FU_TEXT,'alpha')])
    c,_=await live_fu(tmp_path,policy)
    await ack_all(c)
    assert c.followups_left==FOLLOWUP_CAP-1
    restored=Controller(c.store,source='tinker',policy=ScriptPolicy([]),state=c.store.get_session(c.state['id']),prompt_version='v2')
    assert restored.followups_left==FOLLOWUP_CAP


async def test_a_zero_applied_mark_requests_no_followup(tmp_path):
    policy=ScriptPolicy([word(FU_TEXT,'alpha')])
    c,_=await live_fu(tmp_path,policy)
    await ack_all(c,applied=False)
    assert len(policy.seen)==1 and c.followups_left==FOLLOWUP_CAP


async def test_prompt_version_v1_never_follows_up(tmp_path):
    policy=ScriptPolicy([word(FU_TEXT,'alpha')])
    c,_=await live_fu(tmp_path,policy,version='v1')
    await ack_all(c)
    assert len(policy.seen)==1 and c.followups_left==FOLLOWUP_CAP


async def test_no_followup_while_paused(tmp_path):
    c=Controller(Store(tmp_path/'state.sqlite'),source='tinker',policy=ScriptPolicy([word(FU_TEXT,'alpha')]),prompt_version='v2')
    await c.input(text=FU_TEXT,revision=1,typing=False)
    await c.step()
    await ack_all(c)
    assert not c.dirty and c.followups_left==FOLLOWUP_CAP


async def test_respond_requests_no_followup(tmp_path):
    policy=ScriptPolicy([Action(kind='respond',text='Hello')])
    c,_=await live_fu(tmp_path,policy)
    assert c.state['cards'] and len(policy.seen)==1 and c.followups_left==FOLLOWUP_CAP


async def test_delegate_requests_no_followup(tmp_path):
    policy=ScriptPolicy([Action(kind='delegate',query='capital of Egypt')])
    clock=Clock()
    c=Controller(Store(tmp_path/'state.sqlite'),source='tinker',policy=policy,clock=clock,prompt_version='v2',search=HangingSearch())
    await c.set_mode('live')
    await sample(c,clock,FU_TEXT,typing=False)
    await asyncio.sleep(.05)  # the lookup never returns, so no tool result moves the stream
    assert len(policy.seen)==1 and c.state['snapshot']['tools'] and c.followups_left==FOLLOWUP_CAP
    await c.close()


async def test_skip_and_integrate_request_no_followup(tmp_path):
    for kind in ('skip','integrate'):
        sub=tmp_path/kind; sub.mkdir()
        policy=ScriptPolicy([])
        c,clock=await live_fu(sub,policy,text='What is the capital of Egypt? I forget.')
        tool=add_tool(c)
        policy.script=[None]*len(policy.seen)+[integrate(tool) if kind=='integrate' else Action(kind='skip',lookup_id=tool.id,reason='not needed')]
        await sample(c,clock,'What is the capital of Egypt? I forget. Hmm.',typing=False); await settle(c)
        assert idle_decisions(c)[-1]==kind and c.state['decisions'][-1]['outcome']=='executed'
        assert len(policy.seen)==2 and c.followups_left==FOLLOWUP_CAP


async def test_a_followup_whose_text_moved_follows_the_stale_rule(tmp_path):
    policy=ScriptPolicy([word(FU_TEXT,'alpha'),Action(kind='respond',text='Hello'),word(FU_TEXT,'beta')],hold_at=1)
    c,clock=await live_fu(tmp_path,policy)
    ack=asyncio.create_task(ack_all(c))
    await asyncio.wait_for(policy.started.wait(),2)  # the follow-up is working
    await sample(c,clock,'well '+FU_TEXT,typing=False)
    policy.release.set(); await ack
    d=next(d for d in c.state['decisions'] if d['selected_action']=='respond')
    assert d['outcome']=='blocked' and 'State changed' in d['reason'] and not c.state['cards']


async def test_a_followup_mark_whose_text_moved_is_relocated(tmp_path):
    policy=ScriptPolicy([word(FU_TEXT,'alpha'),word(FU_TEXT,'beta')],hold_at=1)
    c,clock=await live_fu(tmp_path,policy)
    ack=asyncio.create_task(ack_all(c))
    await asyncio.wait_for(policy.started.wait(),2)
    await sample(c,clock,'well '+FU_TEXT,typing=False)
    policy.release.set(); await ack
    d=next(d for d in c.state['decisions'] if d['action'] and d['action'].get('quote')=='beta')
    assert d['outcome']=='waiting'
    assert any(e['action']['quote']=='beta' and e['action']['start']=='well alpha beta'.index('beta') for e in c.state['effects'])


# --- final review: canonical recorded actions (I1) ----------------------------------

def test_model_action_goes_through_canonical_action(monkeypatch):
    from app import controller
    seen=[]
    real=controller.canonical_action
    monkeypatch.setattr(controller,'canonical_action',lambda a: seen.append(a) or real(a))
    for a in (Action(kind='mark',start=0,end=2,quote='um',category='filler'),Action(kind='delegate',query='q'),
              Action(kind='respond',text='hi'),Action(kind='idle')):
        out=controller.model_action(a,[])
        assert list(out)==list(real(out))
    assert len(seen)==4


# --- final review I5: a restart's re-marks are recorded, not repeated ----------------

class MultiScript:
    """Trained-style fake: call i returns the list of mark Actions script[i] (idle afterwards)."""
    def __init__(self,script): self.script=list(script); self.seen=[]
    async def decide(self,s,stream_text):
        i=len(self.seen); self.seen.append(stream_text)
        actions=self.script[i] if i<len(self.script) and self.script[i] else [Action(kind='idle')]
        return Decision(snapshot=s,selected_action=actions[0].kind,action=actions[0],actions=actions,provenance='tinker')


R_TEXT='one two three four five six'


async def _marked_then_restarted(tmp_path,after_restart,forget_prior=True):
    """Mark 'two' (acked, plus its idle follow-up), type more, then edit an earlier chunk (a restart).

    A restart now carries the stream's prior lines, so the editor mark is still shown to the model;
    `forget_prior` empties the stream's lines first, as in a session saved before a restart kept
    them, which is the state the item-5 re-mark path exists for."""
    policy=MultiScript([[word('one two three','two')],None,None,after_restart])
    c,clock=await live_fu(tmp_path,policy,text='one two three')
    await ack_all(c)
    await sample(c,clock,R_TEXT,typing=False); await settle(c)
    assert len(policy.seen)==3 and c.stream.restarts==0
    if forget_prior:
        c.stream._prior.clear(); c._save_stream()
    await sample(c,clock,'ONE'+R_TEXT[3:],typing=False); await settle(c)
    assert c.stream.restarts==1 and [m['quote'] for m in c.state['snapshot']['marks']]==['two']
    return c,policy


async def test_remarking_spans_already_marked_records_one_line_without_effects_or_followup(tmp_path):
    c,policy=await _marked_then_restarted(tmp_path,[word(R_TEXT,'two')])
    assert len(policy.seen)==4  # no follow-up after a decision that applied no new span
    d=c.state['decisions'][-1]
    assert d['outcome']=='executed' and d['reason']=='Already marked' and not c.state['effects']
    assert prior_lines(c)==[{'action':'mark','kind':'word','spans':['two'],'style':'highlight'}]
    assert '"spans": ["two"]' in c.stream.render(10**9,version='v2')[0]


async def test_a_mix_of_new_and_already_marked_spans_makes_one_effect_and_one_line(tmp_path):
    c,policy=await _marked_then_restarted(tmp_path,[word(R_TEXT,'two'),word(R_TEXT,'five')])
    assert [e['action']['quote'] for e in c.state['effects']]==['five'] and prior_lines(c)==[]
    await ack_all(c)
    assert prior_lines(c)==[{'action':'mark','kind':'word','spans':['two','five'],'style':'highlight'}]
    assert c.state['decisions'][3]['outcome']=='executed'
    assert len(policy.seen)==5  # the new span applied, so one follow-up runs


async def test_a_remark_the_stream_already_shows_is_still_skipped(tmp_path):
    # Without a restart the prior line is still in the stream: nothing to record again.
    policy=MultiScript([[word(FU_TEXT,'alpha')],[word(FU_TEXT,'alpha')]])
    c,_=await live_fu(tmp_path,policy)
    await ack_all(c)
    d=c.state['decisions'][-1]
    assert d['outcome']=='skipped' and d['reason']=='Span is already marked'
    assert prior_lines(c)==[{'action':'mark','kind':'word','spans':['alpha'],'style':'highlight'}]


# --- a restart keeps the assistant's history: marks (filtered), lookups, prior actions --------

async def _marked_then_edited(tmp_path,edited,extra=None):
    policy=MultiScript([[word('one two three','two')]])
    c,clock=await live_fu(tmp_path,policy,text='one two three')
    await ack_all(c)
    await sample(c,clock,R_TEXT,typing=False); await settle(c)
    assert c.stream.restarts==0
    n=len(policy.seen)
    if extra: extra(c)
    await sample(c,clock,edited,typing=False); await settle(c)
    assert c.stream.restarts==1 and len(policy.seen)>n
    return c,policy


async def test_an_early_edit_that_keeps_the_marked_word_still_shows_the_mark_line_to_the_model(tmp_path):
    c,policy=await _marked_then_edited(tmp_path,'ONE'+R_TEXT[3:])
    assert '"spans": ["two"]' in policy.seen[-1] and '<assistant_action after=0>' in policy.seen[-1]
    assert prior_lines(c)==[{'action':'mark','kind':'word','spans':['two'],'style':'highlight'}]
    # The model re-marking it is skipped like any mark the stream already shows.
    assert [m['quote'] for m in c.state['snapshot']['marks']]==['two']


async def test_an_early_edit_that_deletes_the_marked_word_drops_the_mark_line(tmp_path):
    c,policy=await _marked_then_edited(tmp_path,'ONE '+R_TEXT[8:])
    assert 'two' not in R_TEXT[8:] and '<assistant_action' not in policy.seen[-1]
    assert prior_lines(c)==[]


async def test_a_lookup_result_present_before_a_restart_is_still_in_the_stream_after_it(tmp_path):
    def add(c):
        c._tool_result('lookup_0','capital of Egypt: Cairo')
    c,policy=await _marked_then_edited(tmp_path,'ONE'+R_TEXT[3:],extra=add)
    assert 'lookup_0' in policy.seen[-1] and 'lookup_ready' in policy.seen[-1] and 'capital of Egypt: Cairo' in policy.seen[-1]
    # So a later integrate/skip is still recorded, after the carried tool event.
    c.stream.record_action({'action':'skip','source':'lookup_0','reason':'r'})
    last=c.stream.to_json()
    tool_idx=next(e['index'] for e in last['events'] if e['source']=='tool')
    assert last['prior'][-1]['after_index']==last['events'][-1]['index'] and tool_idx==1


async def test_an_early_edit_keeps_a_recorded_delegate_and_respond_line(tmp_path):
    c,clock=await live_fu(tmp_path,ScriptPolicy([]),text='one two three')
    c._record_dict({'action':'respond','text':'hi'})
    await sample(c,clock,'one two three four five',typing=False); await settle(c)
    await sample(c,clock,'ONE two three four five',typing=False); await settle(c)
    assert c.stream.restarts==1 and prior_lines(c)==[{'action':'respond','text':'hi'}]


# --- final review 19: one startup line names the prompt version and follow-ups --------

@pytest.mark.parametrize('version,line',[(None,'prompt version v1; follow-ups off'),('v2','prompt version v2; follow-ups on')])
def test_startup_line_names_prompt_version_and_followups(monkeypatch,tmp_path,capsys,version,line):
    from app.main import create_app
    if version: monkeypatch.setenv('TINKER_PROMPT_VERSION',version)
    else: monkeypatch.delenv('TINKER_PROMPT_VERSION',raising=False)
    create_app(tmp_path/'s.sqlite')
    out=capsys.readouterr().out.strip().splitlines()
    assert out==[line]
