import {useEffect,useRef,useState} from 'react'
import {api} from './api'
import {ActionPanel} from './ActionPanel'
import {DocumentEditor} from './DocumentEditor'
import {createSampler,type Sampler} from './sampler'
import type {Ack,Session,Suppression} from './contracts'

type Source='fixture'|'tinker'
// prompt_version mirrors the server snapshot so effects still match in the editor; it is never sent.
type Local={text:string;revision:number;prompt_version:number;generation:number;mode:'live'|'paused';typing:boolean;undo_suppressions:Suppression[]}
const EMPTY:Local={text:'',revision:0,prompt_version:0,generation:0,mode:'paused',typing:false,undo_suppressions:[]}
const SETTLED=new Set(['Paused','Following your writing'])

/** The server status, plus what the latest decision did once it has settled ("Paused · marked “um”"). */
function statusLine(s:Session){
 const d=s.decisions.at(-1),a=d?.action
 if(s.busy||!SETTLED.has(s.status)||d?.outcome!=='executed'||!a)return s.status
 const did={mark:`marked “${a.quote}”`,delegate:`looking up “${a.query}”`,integrate:'held a fact',respond:'replied',skip:'dropped a lookup',backchannel:'reacted',idle:''}[a.kind]
 return did?`${s.status} · ${did}`:s.status
}

export default function App(){
 const [session,setSession]=useState<Session|null>(null)
 const sid=useRef('')
 const lastAccepted=useRef(0)
 const [local,setLocal]=useState<Local>(EMPTY);const current=useRef(local);current.current=local
 const [source,setSource]=useState<Source>('fixture')
 const [error,setError]=useState('')
 const [resetKey,setResetKey]=useState(0)
 const [stepping,setStepping]=useState(false)
 const queue=useRef<Promise<unknown>>(Promise.resolve())
 // The writer's edits are sampled on the typing clock (sampler.ts), one sampler per session.
 const sampler=useRef<Sampler|null>(null)
 const mounted=useRef(false)

 function update(value:Local){current.current=value;setLocal(value)}
 function accept(s:Session){if(s.id===sid.current&&s.last_event>=lastAccepted.current){lastAccepted.current=s.last_event;setSession(s);if(s.snapshot.generation>current.current.generation)update({...current.current,generation:s.snapshot.generation})}}
 async function refresh(){if(!sid.current)return;const id=sid.current;try{const s=await api<Session>(`/sessions/${id}`);if(sid.current===id)accept(s)}catch(e){setError((e as Error).message)}}
 function enqueue(path:string,body?:unknown,method?:string){
  const id=sid.current
  const task=queue.current.catch(()=>{}).then(async()=>{const response=await api<Session>(path,body,method);if(response?.id===id)accept(response);return response})
  queue.current=task.catch(e=>{setError((e as Error).message)})
  return task
 }
 // The backend still accepts the old prompt-bar fields; the one box always sends them empty.
 function sendInput(value:Local){const {text,revision,typing,undo_suppressions}=value;return enqueue(`/sessions/${sid.current}/events`,{text,revision,prompt:'',prompt_version:0,typing,undo_suppressions})}
 /** One sample: the full current text with the sampler's typing flag; the pause sample (typing false) is always sent. */
 function sample(id:string,typing:boolean){
  if(!mounted.current||!id||id!==sid.current)return
  const next=current.current.typing===typing?current.current:{...current.current,typing}
  if(next!==current.current)update(next)
  void sendInput(next)
 }
 function startSampler(){sampler.current?.dispose();const id=sid.current;sampler.current=mounted.current?createSampler(typing=>sample(id,typing)):null}
 async function create(next:Source,restore=false){
  setError('')
  sampler.current?.dispose()  // nothing pending may post for the session being left
  let created=false
  try{
   if(sid.current){await enqueue(`/sessions/${sid.current}/mode`,{mode:'paused'})}
   let s:Session
   const saved=restore?localStorage.getItem('interaction-session'):null
   if(saved){try{s=await api<Session>(`/sessions/${saved}`)}catch{s=await api<Session>('/sessions',{source:next})}}
   else s=await api<Session>('/sessions',{source:next})
   sid.current=s.id;lastAccepted.current=s.last_event;localStorage.setItem('interaction-session',s.id);setSource(s.source);setSession(s)
   const p=s.snapshot;update({text:p.text,revision:p.revision,prompt_version:p.prompt_version,generation:p.generation,mode:p.mode,typing:false,undo_suppressions:p.undo_suppressions})
   setResetKey(k=>k+1);queue.current=Promise.resolve();created=true
  }catch(e){setError(`Could not reach the local server: ${(e as Error).message}`)}
  // A failed switch keeps the old session, whose burst lost its sampler: restart the burst so
  // it still ends with a typing:false pause sample.
  finally{startSampler();if(!created&&current.current.typing)sampler.current?.edit()}
 }
 useEffect(()=>{mounted.current=true;void create('fixture',true);return()=>{mounted.current=false;sampler.current?.dispose();sampler.current=null}},[])
 useEffect(()=>{
  if(!session?.id)return
  const events=new EventSource(`/api/sessions/${session.id}/stream?after=${session.last_event}`)
  let reading=false;let dirty=false
  events.onmessage=()=>{dirty=true;if(reading)return;reading=true;void(async()=>{while(dirty){dirty=false;await refresh()}reading=false})()}
  events.onerror=()=>{/* EventSource reconnects with Last-Event-ID; keep the editor usable. */}
  return()=>events.close()
 },[session?.id])
 function onChange(text:string,suppressions:Suppression[],origin:string){
  // Assistant edits are not typing: they keep their single immediate post. The writer's own
  // edits (input, undo, redo) are typing until the sampler's pause sample turns it off.
  const assistant=origin==='assistant'
  const next={...current.current,text,revision:current.current.revision+1,typing:!assistant,undo_suppressions:suppressions}
  update(next)
  if(assistant)void sendInput(next)
  else sampler.current?.edit()
 }
 async function mode(next:'live'|'paused'){
  update({...current.current,mode:next,generation:current.current.generation+1})
  try{await enqueue(`/sessions/${sid.current}/mode`,{mode:next})}catch{/* surfaced by queue */}
 }
 async function step(){setStepping(true);setError('');const id=sid.current;try{await queue.current;const result=await api<Session>(`/sessions/${id}/step`,{});if(sid.current===id)accept(result)}catch(e){setError((e as Error).message)}finally{setStepping(false)}}
 // While the writer is mid-burst the sampler's next tick and pause sample carry the text, so an
 // applied effect posts only when the writer is not typing (no extra post off the clock).
 function ack(id:string,value:Ack){void enqueue(`/sessions/${sid.current}/effects/${id}/ack`,value);if(value.applied&&!current.current.typing)void sendInput(current.current)}

 const connected=!!session
 const busy=!!session?.busy||stepping
 // The model says one thing at a time: its newest statement replaces the one before.
 const said=session?.cards.at(-1)
 return <div className="page">
  <h1 className="visually-hidden">Interaction lab</h1>
  <div className="controls" role="group" aria-label="Model controls">
   <button type="button" aria-pressed={local.mode==='live'} disabled={!connected} onClick={()=>void mode('live')}>Live</button>
   <button type="button" aria-pressed={local.mode==='paused'} disabled={!connected} onClick={()=>void mode('paused')}>Pause</button>
   <button type="button" aria-busy={stepping} disabled={!connected||local.mode!=='paused'||busy} onClick={()=>void step()}>Step</button>
   <select aria-label="Model source" value={source} disabled={!connected||stepping} onChange={e=>void create(e.target.value as Source)}>
    <option value="fixture">Fixture</option>
    <option value="tinker">Trained checkpoint</option>
   </select>
  </div>
  <main className="workspace">
   <div className="writing">
    <section className="model-says" aria-label="Model" aria-live="polite">
     {said&&<article key={said.id} className={said.kind==='backchannel'?'card reaction':'card'}>
      <p className="card-label">{said.kind==='backchannel'?`${said.emotion} · ${said.level}`:said.source?'Held fact':said.query?'Reply':'Response'}</p>
      <p className="card-text">{said.text}</p>
      {said.query&&<p className="card-query">re: {said.query}</p>}
      {said.source&&<a href={said.source.url} target="_blank" rel="noreferrer">{said.source.title}</a>}
     </article>}
    </section>
    <div className="box">
     {!local.text&&<p className="placeholder" aria-hidden="true">Write, or give an instruction.</p>}
     <DocumentEditor key={resetKey} {...local} initial_marks={session?.snapshot.marks??[]} effects={session?.effects??[]} onChange={onChange} onAck={ack}/>
    </div>
    <p className="status" role="status">{session?statusLine(session):(error?'':'Connecting…')}</p>
    {error&&<p className="error" role="alert">{error} <button type="button" onClick={()=>setError('')}>Dismiss</button></p>}
   </div>
   <ActionPanel decision={session?.decisions.at(-1)}/>
  </main>
 </div>
}
