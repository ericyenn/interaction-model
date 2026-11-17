import {useEffect,useRef} from 'react'
import {EditorState,StateEffect,StateField,Transaction} from '@codemirror/state'
import {EditorView,Decoration,keymap,type DecorationSet} from '@codemirror/view'
import {history,historyKeymap,undo,redo,isolateHistory} from '@codemirror/commands'
import type {Ack,Action,Effect,Suppression} from './contracts'

interface Current {text:string;revision:number;prompt_version:number;generation:number;mode:'live'|'paused';typing:boolean}
export function checkEffect(e:Effect,c:Current,seen:Set<string>):string|null {
 if(seen.has(e.id)) return 'Duplicate effect'
 // A mark changes no text, so a mark from an older revision may still land: the span check below decides.
 if((e.action.kind!=='mark'&&e.revision!==c.revision)||e.prompt_version!==c.prompt_version||e.generation!==c.generation) return 'Document or prompt changed'
 if(c.mode==='paused'&&!e.manual) return 'Automatic effects are paused'
 if(c.typing&&e.action.kind!=='mark') return 'Writer is typing'
 const {start,end,quote}=e.action
 if(start==null||end==null||start<0||end<=start||end>c.text.length||c.text.slice(start,end)!==quote) return 'Target span no longer matches'
 const splits=(pos:number)=>pos>0&&pos<c.text.length&&/[\uD800-\uDBFF]/.test(c.text[pos-1])&&/[\uDC00-\uDFFF]/.test(c.text[pos])
 if(splits(start)||splits(end)) return 'Target span splits a character'
 return null
}
const markEffect=StateEffect.define<Action|null>()
const marks=StateField.define<DecorationSet>({
 create:()=>Decoration.none,
 update(value,tr){
  value=value.map(tr.changes)
  for(const effect of tr.effects) if(effect.is(markEffect)){
   if(!effect.value) value=Decoration.none
   else {const a=effect.value;value=value.update({filter:(from,to)=>from!==a.start||to!==a.end,add:[Decoration.mark({class:'model-mark',attributes:{title:a.category||'Model annotation'}}).range(a.start!,a.end!)],sort:true})}
  }
  return value
 },provide:f=>EditorView.decorations.from(f)
})
interface Props extends Current {initial_marks?:Action[];undo_suppressions?:Suppression[];effects:Effect[];onChange:(text:string,suppressions:Suppression[],origin:string)=>void;onAck:(id:string,ack:Ack)=>void;onReady?:(commands:{undo:()=>void;redo:()=>void})=>void}
export function DocumentEditor(props:Props){
 const host=useRef<HTMLDivElement>(null)
 const view=useRef<EditorView|null>(null)
 const latest=useRef(props);latest.current=props
 const seen=useRef(new Set<string>())
 const edits=useRef<{action:Action;prompt_version:number}[]>([])
 const suppressions=useRef<Suppression[]>(props.undo_suppressions??[])
 const mountedPrompt=useRef(props.prompt_version)
 useEffect(()=>{
  const v=new EditorView({parent:host.current!,state:EditorState.create({doc:latest.current.text,extensions:[
   history(),keymap.of(historyKeymap),marks,EditorView.lineWrapping,
   EditorView.contentAttributes.of({'aria-label':'Document','role':'textbox','aria-multiline':'true','spellcheck':'true'}),
   EditorView.updateListener.of(update=>{
    if(!update.docChanged) return
    const text=update.state.doc.toString()
    const isUndo=update.transactions.some(t=>t.isUserEvent('undo'))
    const isRedo=update.transactions.some(t=>t.isUserEvent('redo'))
    const assistant=update.transactions.some(t=>t.isUserEvent('input.assistant'))
    suppressions.current=suppressions.current.flatMap(s=>{
     const start=update.changes.mapPos(s.start,1),end=update.changes.mapPos(s.end,-1)
     return text.slice(start,end)===s.quote?[{...s,start,end}]:[]
    })
    if(isUndo){
     const restored=[...edits.current].reverse().find(e=>e.prompt_version===latest.current.prompt_version&&text.slice(e.action.start!,e.action.start!+e.action.quote.length)===e.action.quote)
     if(restored){const a=restored.action;suppressions.current.push({start:a.start!,end:a.start!+a.quote.length,quote:a.quote,prompt_version:restored.prompt_version})}
    }
    if(isRedo) suppressions.current=[]
    latest.current.onChange(text,suppressions.current,isUndo?'undo':isRedo?'redo':assistant?'assistant':'input')
   })
  ]})})
  view.current=v
  for(const a of latest.current.initial_marks??[]){
   if(a.start!=null&&a.end!=null&&a.end<=v.state.doc.length&&v.state.doc.sliceString(a.start,a.end)===a.quote) v.dispatch({effects:markEffect.of(a)})
  }
  latest.current.onReady?.({undo:()=>{undo(v);v.focus()},redo:()=>{redo(v);v.focus()}})
  return()=>{v.destroy();view.current=null}
 },[])
 useEffect(()=>{
  if(mountedPrompt.current===props.prompt_version)return
  mountedPrompt.current=props.prompt_version
  suppressions.current=[]
  view.current?.dispatch({effects:markEffect.of(null)})
 },[props.prompt_version])
 useEffect(()=>{
  const v=view.current
  if(!v) return
  for(const e of props.effects){
   if(seen.current.has(e.id)) continue
   const current={...latest.current,text:v.state.doc.toString()}
   const reason=checkEffect(e,current,seen.current)
   seen.current.add(e.id)
   if(reason){latest.current.onAck(e.id,{applied:false,resulting_revision:current.revision,reason});continue}
   if(e.action.kind==='mark') v.dispatch({effects:markEffect.of(e.action)})
   else {
    edits.current.push({action:e.action,prompt_version:current.prompt_version})
    v.dispatch({changes:{from:e.action.start!,to:e.action.end!,insert:e.action.replacement},annotations:[Transaction.userEvent.of('input.assistant'),isolateHistory.of('full')]})
   }
   latest.current.onAck(e.id,{applied:true,resulting_revision:current.revision+(e.action.kind==='mark'?0:1),reason:'Editor accepted transaction'})
  }
 },[props.effects])
 return <div ref={host} className="document-editor"/>
}
