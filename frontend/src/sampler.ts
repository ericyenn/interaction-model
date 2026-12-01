// The typing sampling clock, mirrored from backend/app/contract.py (keep the two in step).
export const SAMPLE_FIRST_MS=350   // first sample after the first edit of a burst
export const SAMPLE_TYPING_MS=650  // then one sample per tick while edits continue
export const SAMPLE_PAUSE_MS=1800  // and one typing:false sample after the last edit

type Handle=ReturnType<typeof setTimeout>
export interface Timers {setTimeout:(fn:()=>void,ms:number)=>Handle;clearTimeout:(handle:Handle)=>void}
export interface Sampler {edit():void;dispose():void}

// Resolve the globals at call time so fake timers installed after creation still apply.
const GLOBAL_TIMERS:Timers={setTimeout:(fn,ms)=>setTimeout(fn,ms),clearTimeout:handle=>clearTimeout(handle)}

/**
 * Call `edit()` on every text change. `send(true)` fires SAMPLE_FIRST_MS after the first edit
 * of a burst, then every SAMPLE_TYPING_MS while edits continue (only when there were edits since
 * the last send). `send(false)` fires exactly once, SAMPLE_PAUSE_MS after the last edit, whatever
 * the edit was: the sampler never looks at the text, so a delete-only edit or one that restores
 * the last sampled text still gets its pause sample. `send` reads the latest full text itself.
 */
export function createSampler(send:(typing:boolean)=>void,timers:Timers=GLOBAL_TIMERS):Sampler{
 let tick:Handle|null=null,pause:Handle|null=null
 let dirty=false,disposed=false
 function stop(){
  if(tick!==null)timers.clearTimeout(tick)
  if(pause!==null)timers.clearTimeout(pause)
  tick=pause=null
 }
 function onTick(){
  tick=timers.setTimeout(onTick,SAMPLE_TYPING_MS)
  if(!dirty)return
  dirty=false
  send(true)
 }
 function onPause(){
  stop()
  dirty=false
  send(false)
 }
 return {
  edit(){
   if(disposed)return
   dirty=true
   if(tick===null)tick=timers.setTimeout(onTick,SAMPLE_FIRST_MS)
   if(pause!==null)timers.clearTimeout(pause)
   pause=timers.setTimeout(onPause,SAMPLE_PAUSE_MS)
  },
  dispose(){disposed=true;stop()},
 }
}
