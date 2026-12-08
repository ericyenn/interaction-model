import asyncio
import inspect
import re
import time
from collections import Counter
from .action_map import lookup_alias, relocate_mark
from .contract import FOLLOWUP_CAP
from .contracts import Action, Decision, Effect, EffectAck, InputEvent, Snapshot, Tool, uid, utf16_len, validate_span
from .fixture_policy import FixturePolicy
from .schema import APP_PROMPT_VERSIONS as PROMPT_VERSIONS, canonical_action, mark_spans
from .stream import StreamBuilder
from .trained_policy import RENDER_MAX_CHARS, TrainedPolicy, TrainedTransport, safe_reason

EMPTY='Nothing to read yet'
WAITING='Waiting for a complete word'
RESTARTED='Edit outside the latest chunk; stream restarted from the full text'
CLEARED='Box cleared; stream restarted'
TRUNCATED='Stream truncated: oldest events dropped to fit the prompt limit'
LEGACY_INPUT={'schema_version','prompt','prompt_version'}  # prompt-bar fields are ignored
TRAINED_FACT_MAX=300
V3_MAX_PENDING=3  # lookups in flight at once (v3 allows several)


def request_deleted(context,text):
    """The text a lookup was asked from is gone: the box is empty, or fewer than half the words at the end of
    that text remain (a typo fix or more typing keeps them)."""
    if not text.strip():
        return True
    words=re.findall(r"[a-z0-9']{3,}",context[-120:].lower())
    if not words:
        return False
    present=set(re.findall(r"[a-z0-9']{3,}",text.lower()))
    return sum(w in present for w in words)<len(words)/2


def map_spans(old,new,spans):
    """Carry mark-like spans (UTF-16 offsets plus quote) through the edit from `old` to `new`.

    The edit is the region between the longest common prefix and suffix. Spans
    before it stay, spans after it shift by the length change, spans overlapping it
    are dropped; validate_span guards the result.
    """
    p,n=0,min(len(old),len(new))
    while p<n and old[p]==new[p]:
        p+=1
    q=0
    while q<n-p and old[-1-q]==new[-1-q]:
        q+=1
    start,old_end=utf16_len(old[:p]),utf16_len(old[:len(old)-q])
    delta=utf16_len(new)-utf16_len(old)
    kept=[]
    for m in spans:
        if m['end']<=start:
            moved=m
        elif m['start']>=old_end:
            moved={**m,'start':m['start']+delta,'end':m['end']+delta}
        else:
            continue
        if validate_span(new,moved['start'],moved['end'],moved['quote']):
            kept.append(moved)
    return kept


def model_action(a,tools):
    """A legacy Action (or its dump) in the trained model's own action format, for the stream.

    Tools are named by their training-style alias (`lookup_<i>`), as in the tool events.
    """
    a=a if isinstance(a,dict) else a.model_dump()
    kind=a['kind']
    if kind=='mark':
        out={'action':'mark','kind':a['category'],'spans':[a['quote']],'style':'highlight'}
    elif kind=='delegate':
        out={'action':'delegate','tool':'lookup','args':{'query':a['query']}}
    elif kind=='integrate':
        out={'action':'integrate','text':a['text'],'source':lookup_alias(tools,a['lookup_id'])}
    elif kind=='skip':
        out={'action':'skip','reason':a['reason']}
    elif kind=='respond':
        out={'action':'respond','text':a['text']}
    else:
        out={'action':kind}
    return canonical_action(out)  # the same shapes the training targets use


class Controller:
    def __init__(self,store,source='fixture',policy=None,search=None,state=None,clock=time.monotonic,prompt_version='v1'):
        if prompt_version not in PROMPT_VERSIONS:
            raise ValueError(f'unknown prompt version {prompt_version!r}; expected one of {PROMPT_VERSIONS}')
        self.prompt_version=prompt_version  # how prior marks render in the stream
        self.followups_left=FOLLOWUP_CAP  # follow-up decisions still allowed in a row; not saved, a restore starts at the cap
        self.store=store
        self.clock=clock
        # 'tinker' is the fine-tuned checkpoint; the old baseline TinkerPolicy is no longer wired here.
        self.policy=policy or (FixturePolicy() if source=='fixture' else TrainedPolicy(self._transport(store),prompt_version))
        # Trained-style policies take decide(snapshot, stream_text); fixture-style take decide(snapshot).
        self.reads_stream=len(inspect.signature(self.policy.decide).parameters)>=2
        self.search=search
        self.closed=False
        self.worker=None
        self.warmer=None
        self.dirty=False  # the single pending slot: a decision is wanted on the latest stream
        self.tool_tasks=set()
        if state:
            self.state=state
            self.pending_marks=self.state.setdefault('pending_marks',{})
            s=self.state['snapshot']
            resumed=None
            if state.get('stream'):
                resumed=self.now()
                self.stream=StreamBuilder.from_json(state['stream'],now=clock,at=resumed)
            else:
                # Sessions saved before the stream existed start one from the current text.
                self.stream=StreamBuilder(now=clock)
                self.stream.observe(s['text'],typing=False)
            s['mode']='paused'
            s['generation']+=1
            self.state['busy']=False
            self._invalidate_effects('Server restarted; revalidate current state')
            self._save_stream()
            if resumed is not None:
                self._op({'op':'restore','t_ms':round(resumed*1000)})
            for t in s['tools']:
                if t['state']=='pending':
                    t.update(state='failed',reason='Search interrupted by server restart; not retried')
                    if self.prompt_version not in ('v3','v4'):
                        self._tool_result(lookup_alias(s['tools'],t['id']),t['reason'],'lookup_failed')
            self.state['status']='Restored · paused'
        else:
            session_id=uid()
            self.stream=StreamBuilder(now=clock)
            self.state=dict(id=session_id,source=source,snapshot=Snapshot(session_id=session_id).model_dump(),decisions=[],effects=[],cards=[],status='Ready · paused',busy=False,last_event=0,stream=self.stream.to_json(),pending_marks={})
            self.pending_marks=self.state['pending_marks']
            store.create_session(session_id,self.state)
        self.publish('session',{'source':source})

    @staticmethod
    def _transport(store):
        """Tinker (default) or the Modal-served model, by INFERENCE_BACKEND."""
        from .modal_transport import ModalTransport,inference_backend
        return ModalTransport(store) if inference_backend()=='modal' else TrainedTransport(store)

    def warm(self):
        """Prepare the trained transport in the background, so the first decision does not
        pay the cold start. Errors are dropped: the first decision prepares again and shows
        its reason. Started by the app (main.py), never here, so tests make no network call."""
        transport=getattr(self.policy,'transport',None)
        if self.closed or self.warmer is not None or transport is None or not hasattr(transport,'prepare'):
            return
        if self.prompt_version in ('v3','v4') and self.search is None and self.state['source']=='tinker':
            from .agent import AnswerAgent
            self.search=AnswerAgent(self.store)  # warmed too, so the first lookup skips the cold start
        clients=[transport]+([self.search] if hasattr(self.search,'prepare') else [])
        async def run():
            for client in clients:
                try:
                    await asyncio.wait_for(client.prepare(),timeout=getattr(client,'prepare_timeout_s',45))
                except Exception:
                    pass
        self.warmer=asyncio.create_task(run())

    def publish(self,kind,payload):
        if self.closed:
            return
        event_id=self.store.append_event(self.state['id'],kind,payload)
        self.state['last_event']=event_id
        self.state['snapshot']['event_id']=event_id
        self.store.save_session(self.state['id'],self.state)

    def now(self):
        """One clock read, rounded to the millisecond the trace records, so a replay that
        feeds `t_ms/1000` back as `at` reproduces every event gap exactly."""
        return round(self.clock()*1000)/1000

    def _render(self,max_chars):
        return self.stream.render(max_chars,version=self.prompt_version)

    def _save_stream(self):
        self.state['stream']=self.stream.to_json()

    def _op(self,payload):
        """Publish a stream change that is not an input snapshot, for the trace's replay `ops`."""
        self.publish('stream-op',payload)

    def _tool_result(self,tool_id,text,status='lookup_ready'):
        now=self.now()
        self.followups_left=FOLLOWUP_CAP
        self.stream.add_tool_result(tool_id,text,status,at=now)
        self._save_stream()
        self._op({'op':'tool','t_ms':round(now*1000),'tool_id':tool_id,'text':text,'status':status})

    def _observe(self,now):
        """Apply the box as one sampled snapshot; True if the stream gained an event.

        The page samples on the contract's clock, so each input is one snapshot: an
        unfinished last word is held back while typing, and the pause sample brings it in.
        """
        s=self.state['snapshot']
        before=self.stream.restarts
        appended=self.stream.observe_snapshot(s['text'],s['typing'],at=now)
        self._save_stream()
        if self.stream.restarts>before:
            self.publish('stream-restarted',{'reason':RESTARTED if self.stream.text.strip() else CLEARED})
        return appended

    def _record(self,action):
        """Attach a prior action to the latest event: at execute time, or at editor ack for a mark."""
        self._record_dict(model_action(action,self.state['snapshot']['tools']))

    def _record_dict(self,recorded):
        if self.stream.record_action(recorded):
            self._save_stream()
            self._op({'op':'action','action':recorded})

    def _settle_mark(self,effect,applied,reason=''):
        """One mark effect is acknowledged (`applied`) or dropped; when it is the decision's last,
        the decision is settled once: the spans that were applied are recorded as one prior
        action, the outcome is `executed` when at least one span applied (the dropped reasons
        join `reason`) and `blocked` when none did, and a follow-up may be requested. This is
        the single point where a mark decision is complete.

        Spans the decision named that were already marked at exactly that range (`execute`) sit
        in `applied` from the start under `already:<i>` keys, so the recorded line lists them in
        decision order with the acknowledged ones; they never request a follow-up on their own.

        The bookkeeping (`pending_marks`) lives in the saved state, so a restart after a
        partial acknowledgement still records the spans that were applied."""
        did=effect['decision_id']
        pend=self.pending_marks.get(did)
        if pend is None:  # an effect from before this process tracked it: a decision of one
            pend={'order':[effect['id']],'open':[effect['id']],'applied':{},'dropped':[],'ok':''}
            self.pending_marks[did]=pend
        if effect['id'] in pend['open']:
            pend['open'].remove(effect['id'])
        if applied:
            pend['applied'][effect['id']]=effect['action']
            pend['ok']=reason
        else:
            pend['dropped'].append(reason)
        if pend['open']:
            return
        del self.pending_marks[did]
        actions=[pend['applied'][i] for i in pend['order'] if i in pend['applied']]
        new=any(not i.startswith('already:') for i in pend['applied'])
        dropped='; '.join(dict.fromkeys(filter(None,pend['dropped'])))
        d=next((d for d in self.state['decisions'] if d['id']==did),None)
        if d is not None:
            if actions:
                ok=(pend['ok'] or 'Editor accepted transaction') if new else 'Already marked'
                d.update(outcome='executed',reason=f"{ok} · Dropped: {dropped}" if dropped else ok)
            else:
                d.update(outcome='blocked',reason=dropped or 'Editor rejected transaction')
        if actions:
            self._record_dict(canonical_action({'action':'mark','kind':actions[0]['category'],'spans':[a['quote'] for a in actions],'style':'highlight'}))
            if new:  # a decision that applied no new span asks for no follow-up
                self._request_followup()

    def _request_followup(self):
        """One more decision on the unchanged stream, whose only difference is the prior action
        just recorded: v2 prompts only, live mode only, at most FOLLOWUP_CAP in a row (the count
        resets on a new snapshot, a tool result or a restore)."""
        if self.prompt_version not in ('v2','v3','v4') or self.followups_left<=0 or self.closed or self.state['snapshot']['mode']!='live':
            return
        self.followups_left-=1
        self.schedule()

    def _invalidate_effects(self,reason):
        for e in self.state['effects']:
            if e['action']['kind']=='mark':
                self._settle_mark(e,False,reason)
        ids={e['decision_id'] for e in self.state['effects'] if e['action']['kind']!='mark'}
        for d in self.state['decisions']:
            if d['id'] in ids:
                d.update(outcome='blocked',reason=reason)
        self.state['effects']=[]

    def _carry_effects(self,old,new):
        """A revision invalidates pending edits, but a pending mark rides through the edit
        like an applied one (the writer keeps typing while the editor catches up); it is
        dropped only when the edit touches its span."""
        kept=[]
        for e in self.state['effects']:
            if e['action']['kind']=='mark':
                moved=map_spans(old,new,[e['action']])
                if moved:
                    e['action']=moved[0]
                    kept.append(e)
        for e in self.state['effects']:
            if e not in kept and e['action']['kind']=='mark':
                self._settle_mark(e,False,'Document revised')
        dropped={e['decision_id'] for e in self.state['effects'] if e not in kept and e['action']['kind']!='mark'}
        for d in self.state['decisions']:
            if d['id'] in dropped:
                d.update(outcome='blocked',reason='Document revised')
        self.state['effects']=kept

    async def input(self,**kwargs):
        event=InputEvent.model_validate(kwargs)
        s=self.state['snapshot']
        if event.revision<s['revision']:
            raise ValueError('Stale input event')
        if event.revision==s['revision'] and event.text!=s['text']:
            raise ValueError('Text changed without advancing revision')
        data=event.model_dump(exclude=LEGACY_INPUT)
        if all(data[k]==s[k] for k in data):
            return
        self.followups_left=FOLLOWUP_CAP  # a new snapshot (a restart included) ends the follow-up chain
        now=self.now()  # the one clock read for this snapshot: its event times and its trace time
        old_text=s['text']
        if event.revision!=s['revision']:
            self._carry_effects(old_text,event.text)
            # Map marks through the edit as the editor does; drop any the edit touched.
            # (Undo suppressions arrive already mapped by the editor with every event.)
            s['marks']=map_spans(old_text,event.text,s['marks'])
        s.update(data)
        restarts=self.stream.restarts
        appended=self._observe(now)
        cleared=self.stream.restarts>restarts and not self.stream.text.strip()
        if old_text!=s['text'] and self.prompt_version in ('v3','v4'):
            # v3/v4: the model decides when to skip, but a lookup whose request text was deleted (the box
            # cleared, that passage erased) is closed here, so its answer is never said with another one
            for tool in s['tools']:
                if tool['state'] in ('pending','ready') and request_deleted(tool['context_text'],s['text']):
                    tool.update(state='skipped',reason='The request was deleted')
                    if not cleared:  # a cleared box restarts the stream; otherwise the model sees it closed
                        self._record_dict({'action':'skip','source':lookup_alias(s['tools'],tool['id']),
                                           'reason':'the request was deleted'})
                    self.publish('tool',tool)
        if old_text!=s['text'] and self.prompt_version not in ('v3','v4'):  # v3: the model decides when to skip
            for tool in s['tools']:
                if tool['state'] in ('pending','ready') and tool['context_text'] and tool['context_text'] not in s['text']:
                    tool.update(state='skipped',reason='Original unresolved context was removed')
        self.publish('input',{**event.model_dump(),'t_ms':round(now*1000)})
        # A decision follows a new stream event, or a clear (an empty stream: no model call,
        # but the status must move); a fixture-style policy reads the snapshot text rather
        # than the stream, so it decides on every input change.
        if appended or cleared or not self.reads_stream:
            self.schedule()

    async def set_mode(self,mode):
        if mode not in ('live','paused'):
            raise ValueError('Unknown mode')
        self.state['snapshot']['mode']=mode
        self.state['snapshot']['generation']+=1
        self._invalidate_effects('Mode changed; use a fresh decision')
        self.state['status']='Following your writing' if mode=='live' else 'Paused'
        self.publish('mode',{'mode':mode})
        if mode=='live':
            self.schedule()
        else:
            self.dirty=False

    def schedule(self):
        if self.closed or self.state['snapshot']['mode']!='live':
            return
        self.dirty=True
        if self.worker is None or self.worker.done():
            self.worker=asyncio.create_task(self._loop())

    async def _loop(self):
        """One decision at a time, no timer: events during a decision only set `dirty`,
        and exactly one more decision then runs on the latest stream."""
        while self.dirty and not self.closed and self.state['snapshot']['mode']=='live':
            if self.state['busy']:
                # A Step started while paused is still running; never two in flight.
                await asyncio.sleep(.05)
                continue
            self.dirty=False
            await self._run(False)

    async def step(self):
        if self.closed or self.state['snapshot']['mode']!='paused' or self.state['busy']:
            raise ValueError('Step requires paused mode and no in-flight decision')
        return await self._run(True)

    def _snapshot(self):
        return Snapshot.model_validate(self.state['snapshot']).model_copy(deep=True)

    def _empty(self,snapshot,reason=EMPTY):
        """An idle decision made without calling the model."""
        return Decision(snapshot=snapshot,selected_action='idle',action=Action(kind='idle'),outcome='executed',reason=reason,provenance=self.state['source'])

    def _failed(self,snapshot,reason):
        return Decision(snapshot=snapshot,outcome='failed',reason=reason,provenance=self.state['source'])

    async def _decide(self):
        """(snapshot, decision, note); note is 'empty' (no model call), 'truncated' or ''."""
        snapshot=self._snapshot()
        if not snapshot.text.strip():
            return snapshot,self._empty(snapshot),'empty'
        if not self.reads_stream:
            try:
                return snapshot,await self.policy.decide(snapshot),''
            except Exception as exc:
                return snapshot,self._failed(snapshot,f'{type(exc).__name__}: policy unavailable'),''
        transport=getattr(self.policy,'transport',None)
        try:
            if transport is not None and hasattr(transport,'fit'):
                await asyncio.wait_for(transport.prepare(),timeout=getattr(transport,'prepare_timeout_s',45))
                # Re-read after the await so the snapshot and the stream describe the same text.
                snapshot=self._snapshot()
                if not snapshot.text.strip():
                    return snapshot,self._empty(snapshot),'empty'
            # The stream is current as of the last sample (whole words only).
            if not self.stream.text.strip():
                return snapshot,self._empty(snapshot,WAITING),'empty'
            if transport is not None and hasattr(transport,'fit'):
                stream_text,_,dropped=transport.fit(self._render)
            else:
                stream_text,dropped=self._render(RENDER_MAX_CHARS)
        except Exception as exc:
            # Includes a text that can never fit the prompt cap: visible, and no paid call.
            return snapshot,self._failed(snapshot,safe_reason(exc)),''
        try:
            decision=await self.policy.decide(snapshot,stream_text)
            decision.stream_text=stream_text
        except Exception as exc:
            decision=self._failed(snapshot,safe_reason(exc))
        return snapshot,decision,'truncated' if dropped else ''

    async def _run(self,manual):
        self.state['busy']=True
        self.state['status']='Scoring actions…'
        self.publish('working',{})
        snapshot,decision,note=await self._decide()
        if self.closed:
            return decision
        s=self.state['snapshot']
        self.state['decisions'].append(decision.model_dump())
        recorded=self.state['decisions'][-1]
        if note=='empty':
            self.state['status']=recorded['reason']
        elif decision.action is None:
            self.state['status']=decision.reason or 'Decision unavailable'
        elif (snapshot.generation,snapshot.prompt_version)!=(s['generation'],s['prompt_version']) or (
                snapshot.revision!=s['revision'] and decision.action.kind!='mark' and not (
                    self.prompt_version in ('v3','v4') and decision.action.kind in ('delegate','skip','respond','backchannel'))):
            # v3 delegate/skip/respond still hold when the writer kept typing during the decision
            # (decisions take seconds; the model can skip a delegate the new text makes moot)
            recorded.update(outcome='blocked',reason='State changed while the model was working')
        else:
            try:
                if snapshot.revision!=s['revision'] and decision.action.kind=='mark':
                    # Only the text moved while the model worked: re-find the marked word in
                    # the current text, so live marks land while the writer keeps typing.
                    moved=self._relocate_all(decision)
                    decision.action,decision.actions=moved[0],moved
                    recorded['action']=decision.action.model_dump()
                    recorded['actions']=[a.model_dump() for a in moved]
                await self.execute(decision,recorded,manual)
                if decision.reason and recorded['outcome']=='waiting':
                    recorded['reason']=f"{recorded['reason']} · Dropped: {decision.reason}"
            except ValueError as exc:
                recorded.update(outcome='blocked',reason=str(exc))
        if note=='truncated':
            recorded['reason']=f"{recorded['reason']} · {TRUNCATED}" if recorded['reason'] else TRUNCATED
            self.publish('stream-truncated',{'decision_id':recorded['id']})
        self.state['busy']=False
        if decision.action is not None and note!='empty':
            self.state['status']='Paused' if s['mode']=='paused' else 'Following your writing'
        self.publish('decision',recorded)
        return Decision.model_validate(recorded)

    def _relocate_all(self,decision):
        """Re-find every mark of the decision in the current text; one that is gone is dropped
        (its reason joins decision.reason), and ValueError is raised only if none can be placed."""
        s=self.state['snapshot']
        taken=s['marks']+[e['action'] for e in self.state['effects'] if e['action']['kind']=='mark']
        moved,gone=[],[]
        for action in decision.actions or [decision.action]:
            try:
                start,end=relocate_mark(s['text'],action.quote,action.start,taken+[a.model_dump() for a in moved],s['undo_suppressions'])
            except ValueError as exc:
                gone.append(str(exc))
                continue
            moved.append(action.model_copy(update={'start':start,'end':end}))
        if not moved:
            raise ValueError(gone[0])
        decision.reason='; '.join(filter(None,[decision.reason,*gone]))
        return moved

    async def execute(self,decision,recorded,manual):
        action=decision.action
        s=self.state['snapshot']
        if action.kind=='idle':
            recorded.update(outcome='executed',reason='No intervention')
            return
        if action.kind=='mark':
            # One effect per placeable span; the rest are dropped with a reason. A span already
            # marked at exactly that range in the editor that the stream does not show (a restart
            # cleared its line) is recorded as marked, without an effect. The decision fails (or
            # is skipped as already marked) only when nothing can be placed or recorded.
            made,order,already,reasons,skipped=[],[],{},[],False
            shown=Counter(x for p in self.stream.prior_actions for x in mark_spans(p))
            for a in decision.actions or [action]:
                same=lambda m: m.get('start')==a.start and m.get('end')==a.end
                if not validate_span(s['text'],a.start,a.end,a.quote):
                    reasons.append('Span no longer matches the current document')
                elif any(x['start']==a.start and x['quote'].strip()==a.quote.strip() for x in s['undo_suppressions']):
                    reasons.append('Undo suppressed this occurrence')
                elif any(same(m) for m in s['marks']) and shown[a.quote]<=0:
                    key=f'already:{len(already)}'
                    already[key]=a.model_dump(); order.append(key)
                elif any(same(m) for m in s['marks']):
                    shown[a.quote]-=1  # the stream already shows this one
                    reasons.append('Span is already marked'); skipped=True
                elif any(e['action']['kind']=='mark' and same(e['action']) for e in self.state['effects']):
                    reasons.append('Span is already marked'); skipped=True
                else:
                    effect=Effect(decision_id=decision.id,revision=s['revision'],prompt_version=s['prompt_version'],generation=s['generation'],action=a,manual=manual)
                    self.state['effects'].append(effect.model_dump())
                    made.append(effect.id); order.append(effect.id)
            if not made and not already:
                if skipped and len(reasons)==1:
                    recorded.update(outcome='skipped',reason=reasons[0])
                    return
                raise ValueError(reasons[0])
            self.pending_marks[decision.id]={'order':order,'open':list(made),'applied':already,'dropped':[],'ok':''}
            if reasons:
                decision.reason='; '.join(filter(None,[decision.reason,*reasons]))
            if not made:  # every placeable span was already marked: record them now, no effect, no follow-up
                self._settle_mark({'decision_id':decision.id,'id':None},False,'; '.join(reasons))
                return
            recorded.update(outcome='waiting',reason='Awaiting editor acknowledgement')
        elif action.kind=='integrate' and action.destination=='document':
            # The one-box policies never edit the document; the editor-side code stays for replay.
            raise ValueError('Document edits are not available')
        elif self.prompt_version in ('v3','v4') and action.kind in ('delegate','skip','respond'):
            self._execute_v3(action,recorded)
        elif action.kind=='backchannel':
            # v4 reaction: shown at once, even mid-typing (the model holds when the moment is still building);
            # no follow-up decision (the next one comes from new text)
            card=dict(id=uid(),kind='backchannel',text=action.text,emotion=action.emotion,level=action.level,source=None)
            self.state['cards'].append(card)
            self._record_dict({'action':'backchannel','emotion':action.emotion,'level':action.level,'text':action.text})
            self.publish('card',card)
            recorded.update(outcome='executed',reason='Reacted')
        elif action.kind=='delegate':
            normalized=' '.join(action.query.lower().split())
            if any(t['state']=='pending' or ' '.join(t['query'].lower().split())==normalized for t in s['tools']):
                raise ValueError('Lookup already attempted for this query, or another lookup is pending')
            if sum(t['context_revision']==s['revision'] for t in s['tools'])>=3:
                raise ValueError('Three lookup attempts reached for this context')
            tool=Tool(query=action.query,provenance='fixture' if self.state['source']=='fixture' else 'brave',context_revision=s['revision'],context_text=s['text'][-200:])
            s['tools'].append(tool.model_dump())
            self._record(action)
            self.publish('tool-start',tool.model_dump())
            recorded.update(outcome='executed',reason='Background lookup started')
            task=asyncio.create_task(self.lookup(tool))
            self.tool_tasks.add(task); task.add_done_callback(self.tool_tasks.discard)
        elif action.kind=='skip':
            tool=next((t for t in s['tools'] if t['id']==action.lookup_id),None)
            if not tool:
                raise ValueError('Unknown lookup')
            tool.update(state='skipped',reason=action.reason)
            self._record(action)
            recorded.update(outcome='executed',reason=action.reason)
        elif action.kind=='integrate':
            tool=next((t for t in s['tools'] if t['id']==action.lookup_id and t['state']=='ready'),None)
            source=next((v for v in tool['sources'] if v['id']==action.source_id),None) if tool else None
            if tool and tool['context_text'] and tool['context_text'] not in s['text']:
                tool.update(state='skipped',reason='Lookup context is stale')
                raise ValueError('Lookup context is stale')
            if not source or not action.text.strip():
                raise ValueError('Fact needs a ready lookup and one of its sources')
            if decision.provenance=='fixture':
                if action.text not in source['excerpt']:
                    raise ValueError('Fact must quote evidence from a ready lookup')
            elif len(action.text)>TRAINED_FACT_MAX:
                # The trained model paraphrases its tool result; the card shows the source.
                raise ValueError(f'Fact is longer than {TRAINED_FACT_MAX} characters')
            if s['typing']:
                recorded.update(outcome='waiting',reason='Holding fact until a typing pause')
                return
            if action.text.casefold() in s['text'].casefold():
                tool.update(state='skipped',reason='Writer already supplied the result')
                recorded.update(outcome='skipped',reason='Redundant fact')
                return
            card=dict(id=uid(),text=action.text,source=source)
            self.state['cards'].append(card)
            tool['state']='surfaced'
            self._record(action)
            self.publish('card',card)
            recorded.update(outcome='executed',reason='Sourced fact surfaced')
        elif action.kind=='respond':
            # The model decides when the writer addressed it; the rule is only: not mid-typing.
            if s['typing']:
                recorded.update(outcome='waiting',reason='Waiting for a typing pause')
                return
            card=dict(id=uid(),text=action.text)
            self.state['cards'].append(card)
            self._record(action)
            self.publish('card',card)
            recorded.update(outcome='executed',reason='Responded')

    def _execute_v3(self,action,recorded):
        """v3 delegate / skip / respond. Each delegate gets the next `lookup_N` (shown on its prior
        line); skip and respond name theirs. Mirrors the training simulator (synth/points.py `_finish_v3`)."""
        s=self.state['snapshot']
        tools=s['tools']
        if action.kind=='delegate':
            normalized=' '.join(action.query.lower().split())
            if any(t['state'] in ('pending','ready') and ' '.join(t['query'].lower().split())==normalized for t in tools):
                raise ValueError('This lookup is already open')
            if sum(t['state']=='pending' for t in tools)>=V3_MAX_PENDING:
                raise ValueError(f'{V3_MAX_PENDING} lookups already pending')
            tool=Tool(query=action.query,provenance='model',context_revision=s['revision'],context_text=s['text'][-200:])
            tools.append(tool.model_dump())
            self._record_dict({'action':'delegate','task':action.query,'id':lookup_alias(tools,tool.id)})
            self.publish('tool-start',tool.model_dump())
            recorded.update(outcome='executed',reason='Background lookup started')
            task=asyncio.create_task(self.lookup(tool))
            self.tool_tasks.add(task); task.add_done_callback(self.tool_tasks.discard)
            return
        tool=next((t for t in tools if t['id']==action.lookup_id),None)
        if tool is None:
            raise ValueError('Unknown lookup')
        alias=lookup_alias(tools,tool['id'])
        if action.kind=='skip':
            if tool['state'] not in ('pending','ready','failed'):  # a failed one is still open to the model
                raise ValueError('Lookup is not open')
            tool.update(state='skipped',reason=action.reason)
            self._record_dict({'action':'skip','source':alias,'reason':action.reason})
            recorded.update(outcome='executed',reason=action.reason)
        else:
            if tool['state']!='ready':
                raise ValueError('Lookup has no ready result')
            if not action.text.strip():
                raise ValueError('Reply text is empty')
            # No typing hold: the model interrupts only when the text contradicts the result.
            group=uid()
            card=dict(id=uid(),text=action.text,source=None,query=tool['query'],kind='reply',group=group)
            self.state['cards'].append(card)
            tool['state']='surfaced'
            self._record_dict({'action':'respond','source':alias,'text':action.text})
            self.publish('card',card)
            # Every other answer that is ready (and was not skipped) is said in the same breath, as its
            # lookup result; the stream records each as said so the model does not bring it up again.
            for other in tools:
                if other['state']=='ready' and other.get('answer','').strip():
                    extra=dict(id=uid(),text=other['answer'],source=None,query=other['query'],kind='reply',group=group)
                    self.state['cards'].append(extra)
                    other['state']='surfaced'
                    self._record_dict({'action':'respond','source':lookup_alias(tools,other['id']),'text':other['answer']})
                    self.publish('card',extra)
            recorded.update(outcome='executed',reason='Responded')
        if any(t['state'] in ('pending','ready') for t in tools):
            self._request_followup()  # another lookup is still open: decide again (as in training)

    async def lookup(self,tool):
        try:
            if self.search is None and self.prompt_version in ('v3','v4') and self.state['source']=='tinker':
                from .agent import AnswerAgent
                self.search=AnswerAgent(self.store)
            elif self.search is None:
                from .search import SearchAdapter
                self.search=SearchAdapter(self.store,self.state['source'])
            result=await self.search.search(tool)
        except Exception as exc:
            result=tool.model_copy(update=dict(state='failed',reason=f'{type(exc).__name__}: search unavailable'))
        if self.closed:
            return
        current=next((t for t in self.state['snapshot']['tools'] if t['id']==tool.id),None)
        if current is None or current['state']!='pending':
            return  # skipped (or gone) while it ran: the result is dropped
        s=self.state['snapshot']
        if self.prompt_version in ('v3','v4'):
            current.update(result.model_dump())
            if current['state']=='ready' and not current['answer']:  # a search-style result: its top excerpt
                current['answer']=current['sources'][0]['excerpt'] if current['sources'] else ''
                if not current['answer']:
                    current.update(state='failed',reason='Lookup returned no answer')
            if current['state']=='ready':
                # as in training: the answer sentence alone; a failed lookup adds nothing and triggers nothing
                self._tool_result(lookup_alias(s['tools'],current['id']),current['answer'])
            self.publish('tool',current)
            if current['state']=='ready':
                self.schedule()
            return
        if tool.context_text and tool.context_text not in s['text']:
            current.update(state='skipped',reason='Original lookup context is no longer current')
        else:
            current.update(result.model_dump())
            if current['state']=='ready':
                answer=current['sources'][0]['excerpt'] if current['sources'] else 'no results'
                self._tool_result(lookup_alias(s['tools'],current['id']),f"{current['query']}: {answer}")
            elif current['state']=='failed':
                self._tool_result(lookup_alias(s['tools'],current['id']),current['reason'] or 'search unavailable','lookup_failed')
        self.publish('tool',current)
        if current['state'] in ('ready','failed'):  # every tool result is a decision trigger
            self.schedule()

    async def ack(self,effect_id,ack: EffectAck):
        effect=next((e for e in self.state['effects'] if e['id']==effect_id),None)
        if not effect:
            return
        if effect['action']['kind']=='mark':
            # A mark changes no text; the editor's revision may have moved on since publish.
            accepted=ack.applied and ack.resulting_revision>=effect['revision']
        else:
            accepted=ack.applied and ack.resulting_revision==effect['revision']+1
        d=next(d for d in self.state['decisions'] if d['id']==effect['decision_id'])
        reason=ack.reason or ('Editor accepted transaction' if accepted else 'Editor rejected transaction')
        if effect['action']['kind']!='mark':
            d.update(outcome='executed' if accepted else 'blocked',reason=reason)
        if accepted and effect['action']['kind']=='mark':
            self.state['snapshot']['marks'].append(effect['action'])
        self.state['effects']=[e for e in self.state['effects'] if e['id']!=effect_id]
        if effect['action']['kind']=='mark':
            self._settle_mark(effect,accepted,reason)  # settles the decision when this is its last
        self.publish('ack',dict(effect_id=effect_id,decision_id=d['id'],**ack.model_dump()))

    async def close(self):
        self.closed=True
        if self.worker:
            self.worker.cancel()
        for task in self.tool_tasks:
            task.cancel()
        if self.warmer:
            self.warmer.cancel()
        tasks=list(self.tool_tasks)+[t for t in (self.worker,self.warmer) if t]
        await asyncio.gather(*tasks,return_exceptions=True)
