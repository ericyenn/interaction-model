import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ValidationError
from .contracts import Decision, Effect, EffectAck, InputEvent, Snapshot, SessionRecord, RecordedEvent
from .contract import CONTRACT_VERSION, contract_fingerprint
from .controller import Controller
from .schema import APP_PROMPT_VERSIONS as PROMPT_VERSIONS
from .store import Store

ROOT=Path(__file__).resolve().parents[2]
load_dotenv(ROOT/'.env')


class NewSession(BaseModel):
    # The page always runs the trained checkpoint; MODEL_SOURCE=fixture forces the keyless toy policy (e2e tests).
    source: Literal['fixture','tinker']|None=None


def default_source() -> str:
    return 'fixture' if os.getenv('MODEL_SOURCE','tinker')=='fixture' else 'tinker'


class Mode(BaseModel):
    mode: Literal['live','paused']


def validate_export(data):
    if not isinstance(data,dict) or data.get('schema_version')!=1 or not isinstance(data.get('events'),list) or len(data['events'])>20000:
        raise ValueError('Unsupported or malformed session export')
    s=data.get('session',{})
    if not isinstance(s,dict) or s.get('source') not in ('fixture','tinker') or not isinstance(s.get('id'),str):
        raise ValueError('Invalid session metadata')
    normalized=SessionRecord.model_validate(s).model_dump()
    events=[RecordedEvent.model_validate(e).model_dump() for e in data['events']]
    return {'schema_version':1,'session':normalized,'events':events}



def prompt_version_from_env():
    """The prompt version the sessions run on: v1 until a v2 checkpoint exists. Unknown values fail startup."""
    version=os.getenv('TINKER_PROMPT_VERSION','v1')
    if version not in PROMPT_VERSIONS:
        raise ValueError(f'TINKER_PROMPT_VERSION must be one of {PROMPT_VERSIONS}, got {version!r}')
    return version


def create_app(db_path=None):
    PROMPT_VERSION=prompt_version_from_env()
    # A v2 checkpoint needs TINKER_PROMPT_VERSION=v2; follow-up decisions run on v2 prompts only.
    print(f"prompt version {PROMPT_VERSION}; follow-ups {'on' if PROMPT_VERSION in ('v2','v3','v4') else 'off'}",flush=True)
    from .modal_transport import inference_backend
    if inference_backend()=='modal':  # the Tinker default prints nothing extra
        print(f"inference: modal {os.getenv('MODAL_URL','').split('//')[-1].split('/')[0]}",flush=True)
    if PROMPT_VERSION in ('v3','v4'):
        from .agent import answer_model
        print(f'answers: {answer_model()} (delegates go to the answer agent, not Brave)',flush=True)
    store=Store(db_path or os.getenv('INTERACTION_DB',str(ROOT/'data/playground.sqlite')))
    controllers={}

    @asynccontextmanager
    async def lifespan(app):
        yield
        await asyncio.gather(*(c.close() for c in controllers.values()))

    app=FastAPI(title='Interaction lab',lifespan=lifespan)
    app.state.store=store

    def get(sid):
        if sid not in controllers:
            state=store.get_session(sid)
            if not state:
                raise HTTPException(404,'Session not found')
            controllers[sid]=Controller(store,source=state['source'],state=state,prompt_version=PROMPT_VERSION)
            if state['source']=='tinker':
                controllers[sid].warm()
        return controllers[sid]

    @app.get('/api/health')
    def health(): return {'status':'ok'}

    @app.get('/api/usage')
    def usage(): return store.usage()

    @app.post('/api/sessions')
    async def create(body:NewSession):
        source=body.source or default_source()
        c=Controller(store,source=source,prompt_version=PROMPT_VERSION)
        controllers[c.state['id']]=c
        if source=='tinker':
            c.warm()  # the trained client's cold start runs now, not in the first decision
        return c.state

    @app.post('/api/sessions/import')
    async def import_session(request:Request):
        body=await request.body()
        if len(body)>8_000_000:
            raise HTTPException(413,'Session export exceeds 8 MB')
        try:
            return validate_export(json.loads(body))
        except (ValueError,TypeError,KeyError,ValidationError):
            raise HTTPException(422,'Malformed or unsupported recorded session')

    @app.get('/api/sessions/{sid}')
    async def read(sid:str): return get(sid).state

    @app.post('/api/sessions/{sid}/events')
    async def events(sid:str,body:InputEvent):
        c=get(sid)
        try:
            await c.input(**body.model_dump(exclude={'schema_version'}))
        except ValueError as exc:
            raise HTTPException(409,str(exc))
        return c.state

    @app.post('/api/sessions/{sid}/mode')
    async def mode(sid:str,body:Mode):
        c=get(sid); await c.set_mode(body.mode); return c.state

    @app.post('/api/sessions/{sid}/step')
    async def step(sid:str):
        c=get(sid)
        try:
            await c.step()
        except ValueError as exc:
            raise HTTPException(409,str(exc))
        return c.state

    @app.post('/api/sessions/{sid}/effects/{eid}/ack')
    async def ack(sid:str,eid:str,body:EffectAck):
        c=get(sid); await c.ack(eid,body); return c.state

    @app.get('/api/sessions/{sid}/export')
    async def export(sid:str):
        c=get(sid)
        return {'schema_version':1,'session':c.state,'events':store.events_after(sid,0)}

    @app.get('/api/sessions/{sid}/trace')
    async def trace(sid:str):
        c=get(sid)
        # `ops` is every stream change in order: snapshots plus the `stream-op` events (tool
        # results, prior actions, restores). Replaying the ops whose event_id is at most a
        # point's event_id rebuilds the stream that point's prompt was rendered from.
        ops=[]
        for e in store.events_after(sid,0):
            p=e['payload']
            if e['kind']=='input' and 't_ms' in p:
                ops.append({'op':'snapshot','event_id':e['id'],'t_ms':p['t_ms'],'text':p['text'],'typing':p['typing']})
            elif e['kind']=='stream-op':
                ops.append({**p,'event_id':e['id']})
        snapshots=[{k:op[k] for k in ('t_ms','text','typing')} for op in ops if op['op']=='snapshot']
        points=[{'index':i,'event_id':d['snapshot']['event_id'],'stream_text':d.get('stream_text',''),'selected_action':d.get('selected_action'),
                 'action':d.get('action'),'scores':d.get('scores'),'outcome':d['outcome'],'reason':d['reason']} for i,d in enumerate(c.state['decisions'])]
        return {'contract_version':CONTRACT_VERSION,'fingerprint':contract_fingerprint(),'session_id':sid,'snapshots':snapshots,'ops':ops,'points':points}

    @app.delete('/api/sessions/{sid}')
    async def delete(sid:str):
        c=get(sid); await c.close(); controllers.pop(sid,None); store.delete_session(sid)
        return {'cleared':True}

    @app.get('/api/sessions/{sid}/stream')
    async def stream(sid:str,request:Request,after:int=0):
        c=get(sid)
        try:
            cursor=max(after,int(request.headers.get('last-event-id','0')))
        except ValueError:
            raise HTTPException(400,'Invalid event cursor')
        async def generate():
            nonlocal cursor
            while not c.closed and not await request.is_disconnected():
                rows=store.events_after(sid,cursor)
                for row in rows:
                    cursor=row['id']
                    yield f'id: {cursor}\ndata: {json.dumps({"id":cursor,"kind":row["kind"]})}\n\n'
                if not rows:
                    yield ': keepalive\n\n'
                await asyncio.sleep(.3)
        return StreamingResponse(generate(),media_type='text/event-stream',headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})

    return app

app=create_app()
