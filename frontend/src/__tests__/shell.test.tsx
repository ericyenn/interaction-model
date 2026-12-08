import {act,cleanup,fireEvent,render,screen,waitFor,within} from '@testing-library/react'
import {afterEach,beforeEach,expect,test,vi} from 'vitest'
import {EditorView} from '@codemirror/view'
import {undo} from '@codemirror/commands'
import App from '../App'
import type {Decision,Session} from '../contracts'

function decision(id:string,mark:number):Decision{
 const rest=(1-mark)/5
 return {id,snapshot:{} as Decision['snapshot'],scores:{logprobs:{} as never,probabilities:{idle:rest,mark,delegate:rest,skip:rest,respond:rest,backchannel:rest},outside_mass:0,provenance:'fixture'},selected_action:'mark',action:null,outcome:'executed',reason:'',latency_ms:1,provenance:'fixture'}
}
const session:Session={id:'s1',source:'fixture',snapshot:{session_id:'s1',event_id:0,revision:0,prompt_version:0,generation:0,text:'',prompt:'',typing:false,mode:'paused',tools:[],marks:[],undo_suppressions:[],answered_prompt_version:null},decisions:[decision('old',.111),decision('new',.654)],effects:[],cards:[{id:'c1',text:'Apollo 11 landed in 1969.',source:{id:'src',title:'NASA',url:'https://example.test/apollo',excerpt:''}}],status:'Paused',busy:false,last_event:3,stream:{}}

let fetchMock:ReturnType<typeof vi.fn>
let stream:{onmessage:null|(()=>void)}
beforeEach(()=>{
 localStorage.clear()
 fetchMock=vi.fn(async()=>new Response(JSON.stringify(session),{status:200,headers:{'Content-Type':'application/json'}}))
 vi.stubGlobal('fetch',fetchMock)
 vi.stubGlobal('EventSource',class{onmessage=null;onerror=null;constructor(){stream=this}close(){}})
})
afterEach(()=>{cleanup();vi.unstubAllGlobals()})

async function ready(){await act(async()=>{render(<App/>)});await screen.findByText('Paused')}

test('one box: a single textbox named Document and no prompt field',async()=>{
 await ready()
 expect(screen.getAllByRole('textbox')).toHaveLength(1)
 expect(screen.getByRole('textbox',{name:'Document'})).toBeInTheDocument()
 expect(screen.queryByLabelText('Instruction prompt')).not.toBeInTheDocument()
 expect(screen.queryByRole('textbox',{name:/prompt/i})).not.toBeInTheDocument()
})

test('corner controls: Live, Pause and Step, and no model source switch (always the trained checkpoint)',async()=>{
 await ready()
 for(const name of ['Live','Pause','Step']) expect(screen.getByRole('button',{name})).toBeInTheDocument()
 expect(screen.queryByRole('combobox')).not.toBeInTheDocument()
 const created=fetchMock.mock.calls.find(([url,init])=>String(url).endsWith('/api/sessions')&&(init as RequestInit|undefined)?.method==='POST')
 expect(JSON.parse(String((created![1] as RequestInit).body))).toEqual({})
})

test('none of the old header, intro, chips, inspector or footer copy remains',async()=>{
 await ready()
 for(const text of [/Write\. Watch it think/,/Built to notice/,/EXPERIMENT 001/,/TRY AN EXAMPLE/,/Decision history/,/A window into the model/,/TINY INTERACTION MODELS/,/Session tools/,/Untitled document/]) expect(screen.queryByText(text)).not.toBeInTheDocument()
 expect(document.querySelector('header,footer')).toBeNull()
 expect(screen.queryByRole('button',{name:/more|•••|undo|redo/i})).not.toBeInTheDocument()
})

test('the action panel shows only the latest decision, and cards sit inline with their source',async()=>{
 await ready()
 expect(screen.getByText('65.4%')).toBeVisible()
 expect(screen.queryByText('11.1%')).not.toBeInTheDocument()
 expect(screen.getByText('Apollo 11 landed in 1969.')).toBeVisible()
 expect(screen.getByRole('link',{name:'NASA'})).toHaveAttribute('href','https://example.test/apollo')
})

test('a v3 reply card shows the reply and the lookup it answers',async()=>{
 const replied={...session,cards:[{id:'c2',text:'abbey road came out in 1969, perfect for the playlist',source:null,query:'year abbey road came out'}]}
 fetchMock.mockImplementation(async()=>new Response(JSON.stringify(replied),{status:200}))
 render(<App/>)
 await waitFor(()=>expect(screen.getByText('abbey road came out in 1969, perfect for the playlist')).toBeVisible())
 expect(screen.getByText('Speak')).toBeVisible()
 expect(screen.getByText('re: year abbey road came out')).toBeVisible()
})

test('a v4 reaction card shows its emotion, level and text',async()=>{
 const reacted={...session,cards:[{id:'c3',kind:'backchannel',emotion:'surprise',level:3,text:'wait he WHAT',source:null}]}
 fetchMock.mockImplementation(async()=>new Response(JSON.stringify(reacted),{status:200}))
 render(<App/>)
 await waitFor(()=>expect(screen.getByText('wait he WHAT')).toBeVisible())
 expect(screen.getByText('surprise · 3')).toBeVisible()
})

test('the model says one thing at a time, in a box above the typing box',async()=>{
 const said={...session,cards:[{id:'a',text:'first thing',source:null,query:'q1'},{id:'b',kind:'backchannel' as const,emotion:'joy',level:2,text:'ha nice',source:null},{id:'c',text:'latest thing',source:null,query:'q2'}]}
 fetchMock.mockImplementation(async()=>new Response(JSON.stringify(said),{status:200}))
 render(<App/>)
 const box=await screen.findByRole('region',{name:'Model'})
 await waitFor(()=>expect(within(box).getByText('latest thing')).toBeVisible())
 expect(screen.queryByText('first thing')).not.toBeInTheDocument()
 expect(screen.queryByText('ha nice')).not.toBeInTheDocument()
 const editor=screen.getByRole('textbox',{name:'Document'})
 expect(box.compareDocumentPosition(editor)&Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
})

test('the model box is empty until the model says something',async()=>{
 fetchMock.mockImplementation(async()=>new Response(JSON.stringify({...session,cards:[]}),{status:200}))
 render(<App/>)
 const box=await screen.findByRole('region',{name:'Model'})
 expect(box).toHaveTextContent('')
 expect(document.querySelector('.bubble')).toBeNull()
 expect(screen.getByRole('img',{name:'Assistant'})).toHaveTextContent('🤖')
})

test('answers said together share one bubble; an older group is replaced',async()=>{
 const said={...session,cards:[{id:'o',text:'old answer',source:null,query:'q0',group:'g0'},{id:'a',text:'about 384,400 km',source:null,query:'moon distance',group:'g1'},{id:'b',text:'The Hobbit was first published in 1937.',source:null,query:'year hobbit',group:'g1'}]}
 fetchMock.mockImplementation(async()=>new Response(JSON.stringify(said),{status:200}))
 render(<App/>)
 const box=await screen.findByRole('region',{name:'Model'})
 await waitFor(()=>expect(within(box).getByText('about 384,400 km')).toBeVisible())
 expect(within(box).getByText('The Hobbit was first published in 1937.')).toBeVisible()
 expect(within(box).getByText('re: year hobbit')).toBeVisible()
 expect(screen.queryByText('old answer')).not.toBeInTheDocument()
 expect(box.querySelectorAll('.bubble')).toHaveLength(1)
})

test('the robot speaks in a speech bubble',async()=>{
 const said={...session,cards:[{id:'b',kind:'backchannel' as const,emotion:'joy',level:2,text:'ha nice',source:null}]}
 fetchMock.mockImplementation(async()=>new Response(JSON.stringify(said),{status:200}))
 render(<App/>)
 const box=await screen.findByRole('region',{name:'Model'})
 await waitFor(()=>expect(within(box).getByText('ha nice')).toBeVisible())
 expect(within(box).getByText('ha nice').closest('.bubble')).not.toBeNull()
 expect(screen.getByRole('img',{name:'Assistant'})).toHaveClass('speaking')
})

test('the status line names what the latest executed decision did',async()=>{
 const marked={...decision('m',.842),action:{kind:'mark',quote:'basically',start:10,end:19} as Decision['action']}
 fetchMock.mockImplementation(async()=>new Response(JSON.stringify({...session,decisions:[marked]}),{status:200}))
 render(<App/>)
 await waitFor(()=>expect(screen.getByRole('status')).toHaveTextContent('Paused · annotated “basically”'))
})

// The page samples the text on the typing clock (sampler.ts): 350 ms, every 650 ms, pause at 1.8 s.
const events=()=>fetchMock.mock.calls.filter(([url])=>String(url).endsWith('/sessions/s1/events')).map(([,init])=>JSON.parse((init as RequestInit).body as string))
const editor=()=>EditorView.findFromDOM(screen.getByRole('textbox',{name:'Document'}))!
const type=(insert:string)=>act(()=>{const v=editor();v.dispatch({changes:{from:v.state.doc.length,insert}})})
const advance=(ms:number)=>act(async()=>{await vi.advanceTimersByTimeAsync(ms)})
async function withClock(run:()=>Promise<void>){
 await ready()
 vi.useFakeTimers({toFake:['setTimeout','clearTimeout']})
 try{await run()}finally{vi.useRealTimers()}
}

test('typing sends the text with an empty legacy prompt',()=>withClock(async()=>{
 type('underline filler words')
 await advance(350)
 const [body]=events()
 expect(body).toMatchObject({text:'underline filler words',revision:1,prompt:'',prompt_version:0,typing:true})
 expect(body).toHaveProperty('undo_suppressions')
}))

test('keystrokes are not posted one by one: the first sample comes 350 ms after the first edit, with the full text',()=>withClock(async()=>{
 type('h');await advance(100);type('e');await advance(100);type('y')
 await advance(149)
 expect(events()).toHaveLength(0)
 await advance(1)
 expect(events()).toEqual([expect.objectContaining({text:'hey',revision:3,typing:true})])
 expect(screen.getByRole('textbox',{name:'Document'})).toBeInTheDocument()
}))

test('while edits continue the page samples every 650 ms, and never when nothing changed',()=>withClock(async()=>{
 type('one');await advance(350)
 type(' two');await advance(650)
 expect(events().map(b=>[b.text,b.typing])).toEqual([['one',true],['one two',true]])
 await advance(650)  // no edit in this window
 expect(events()).toHaveLength(2)
}))

test('the typing pause is sent after 1.8 s of quiet, not 1.2 s',()=>withClock(async()=>{
 type('hello')
 const pauses=()=>events().filter(b=>b.typing===false)
 await advance(1200)
 expect(pauses()).toHaveLength(0)
 await advance(600)
 expect(pauses()).toEqual([expect.objectContaining({text:'hello',typing:false})])
 await advance(5000)
 expect(pauses()).toHaveLength(1)
}))

test('a delete-only edit followed by silence still sends the pause sample',()=>withClock(async()=>{
 type('hello wor')
 await advance(1800)
 expect(events().at(-1)).toMatchObject({text:'hello wor',typing:false})
 const before=events().length
 act(()=>{const v=editor();v.dispatch({changes:{from:v.state.doc.length-1,to:v.state.doc.length}})})
 await advance(1800)
 expect(events().slice(before).map(b=>[b.text,b.typing])).toEqual([['hello wo',true],['hello wo',false]])
}))

test('an edit that restores the last sampled text still sends the pause sample',()=>withClock(async()=>{
 type('hello')
 await advance(1800)
 const before=events().length
 type('x')
 act(()=>{const v=editor();v.dispatch({changes:{from:v.state.doc.length-1,to:v.state.doc.length}})})
 await advance(1800)
 expect(events().slice(before).map(b=>[b.text,b.typing])).toEqual([['hello',true],['hello',false]])
}))

test('undo is the writer editing: it is sampled, not posted at once, and ends with a pause sample',()=>withClock(async()=>{
 type('hello')
 await advance(1800)
 const before=events().length
 act(()=>{undo(editor())})
 expect(events()).toHaveLength(before)
 await advance(1800)
 expect(events().slice(before).map(b=>[b.text,b.typing])).toEqual([['',true],['',false]])
}))

// A mark on "um" in "um hello", published by the server and picked up through the event stream.
const umMark={id:'m1',decision_id:'d',revision:1,prompt_version:0,generation:0,manual:true,action:{kind:'mark',destination:null,start:0,end:2,quote:'um',category:'filler',replacement:''}} as Session['effects'][number]
async function publish(effect:Session['effects'][number]){
 fetchMock.mockImplementation(async(url:unknown)=>new Response(JSON.stringify(String(url).endsWith('/sessions/s1')?{...session,effects:[effect],last_event:4}:session),{status:200}))
 await act(async()=>{stream.onmessage!();await vi.advanceTimersByTimeAsync(0)})
}
const acks=()=>fetchMock.mock.calls.filter(([url])=>String(url).includes('/effects/m1/ack'))

test('a mark applied mid-burst adds no post off the clock: the sampler alone carries the text',()=>withClock(async()=>{
 type('um hello')
 await advance(100)
 await publish(umMark)
 expect(acks()).toHaveLength(1)
 expect(document.querySelectorAll('.model-mark')).toHaveLength(1)
 expect(events()).toHaveLength(0)
 await advance(250)  // t=350
 expect(events().map(b=>[b.text,b.typing])).toEqual([['um hello',true]])
 await advance(1450)  // t=1800, the pause
 expect(events().map(b=>[b.text,b.typing])).toEqual([['um hello',true],['um hello',false]])
}))

test('an effect applied while the writer is idle still posts once',()=>withClock(async()=>{
 type('um hello')
 await advance(1800)
 const before=events().length
 await publish(umMark)
 expect(acks()).toHaveLength(1)
 expect(events().slice(before)).toEqual([expect.objectContaining({text:'um hello',typing:false})])
 await advance(5000)
 expect(events()).toHaveLength(before+1)
}))

test('nothing is posted after the page goes away',async()=>{
 const {unmount}=render(<App/>);await screen.findByText('Paused')
 vi.useFakeTimers({toFake:['setTimeout','clearTimeout']})
 try{
  type('bye')
  unmount()
  await vi.advanceTimersByTimeAsync(5000)
  expect(events()).toHaveLength(0)
 }finally{vi.useRealTimers()}
})

test('a page load always starts a fresh session (the last one, and its text, is not restored)',async()=>{
 localStorage.setItem('interaction-session','old-session')
 await ready()
 const urls=fetchMock.mock.calls.map(([url,init])=>`${(init as RequestInit|undefined)?.method??'GET'} ${String(url)}`)
 expect(urls.some(u=>u.includes('old-session'))).toBe(false)
 expect(urls.some(u=>u==='POST /api/sessions')).toBe(true)
})
