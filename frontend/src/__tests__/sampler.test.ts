import {afterEach,beforeEach,expect,test,vi} from 'vitest'
import {createSampler,SAMPLE_FIRST_MS,SAMPLE_PAUSE_MS,SAMPLE_TYPING_MS} from '../sampler'

// Each send is recorded as [time, typing] so the tests read as a timeline.
let sends:[number,boolean][]
let start:number
const now=()=>Date.now()-start
function make(){return createSampler(typing=>{sends.push([now(),typing])})}
async function at(ms:number){await vi.advanceTimersByTimeAsync(ms-now())}

beforeEach(()=>{vi.useFakeTimers();start=Date.now();sends=[]})
afterEach(()=>{vi.useRealTimers()})

test('the clock mirrors backend/app/contract.py',()=>{
 expect([SAMPLE_FIRST_MS,SAMPLE_TYPING_MS,SAMPLE_PAUSE_MS]).toEqual([350,650,1800])
})

test('test_first_sample_is_350ms_after_the_first_edit',async()=>{
 const s=make()
 s.edit()
 await at(349)
 expect(sends).toEqual([])
 await at(350)
 expect(sends).toEqual([[350,true]])
})

test('test_samples_every_650ms_only_while_edits_continue',async()=>{
 const s=make()
 for(let t=0;t<=2000;t+=100){await at(t);s.edit()}
 await at(2300)
 expect(sends).toEqual([[350,true],[1000,true],[1650,true],[2300,true]])
 // 2300..2950 has no edits, so the 2950 tick sends nothing.
 await at(3700)
 expect(sends).toHaveLength(4)
})

test('test_pause_sample_fires_once_1800ms_after_the_last_edit',async()=>{
 const s=make()
 for(let t=0;t<=2000;t+=100){await at(t);s.edit()}
 await at(3799)
 expect(sends.filter(([,typing])=>!typing)).toEqual([])
 await at(3800)
 expect(sends.at(-1)).toEqual([3800,false])
 await at(20000)
 expect(sends.filter(([,typing])=>!typing)).toEqual([[3800,false]])
 expect(sends.at(-1)).toEqual([3800,false])
})

test('test_new_burst_after_a_pause_restarts_at_350ms',async()=>{
 const s=make()
 s.edit()
 await at(1800)
 expect(sends).toEqual([[350,true],[1800,false]])
 await at(5000);s.edit()
 await at(5349)
 expect(sends).toHaveLength(2)
 await at(5350)
 expect(sends.at(-1)).toEqual([5350,true])
 await at(6800)
 expect(sends.slice(2)).toEqual([[5350,true],[6800,false]])
})

test('test_dispose_cancels_pending_samples',async()=>{
 const s=make()
 s.edit()
 await at(350)
 s.edit()
 s.dispose()
 s.edit()
 await at(10000)
 expect(sends).toEqual([[350,true]])
})

test('test_no_typing_send_without_new_edits_between_ticks',async()=>{
 const s=make()
 s.edit()
 await at(350)
 // No edit between 350 and 1000: the 1000 tick is silent; the 1650 tick sends the edit made at 1200.
 await at(1200);s.edit()
 await at(1649)
 expect(sends).toEqual([[350,true]])
 await at(1650)
 expect(sends).toEqual([[350,true],[1650,true]])
 await at(3000)
 expect(sends).toEqual([[350,true],[1650,true],[3000,false]])
})

test('a lone edit after a pause (a delete, say) still gets its own pause sample',async()=>{
 // The sampler never looks at the text: a delete-only edit, or one that leaves the text
 // equal to the last sample, still earns a typing sample and the one pause sample.
 const s=make()
 s.edit()
 await at(1800)
 await at(4000);s.edit()
 await at(5800)
 expect(sends).toEqual([[350,true],[1800,false],[4350,true],[5800,false]])
})

test('every edit pushes the pause sample back',async()=>{
 const s=make()
 s.edit()
 await at(1700);s.edit()
 await at(3499)
 expect(sends.filter(([,typing])=>!typing)).toEqual([])
 await at(3500)
 expect(sends.at(-1)).toEqual([3500,false])
})

test('injected timers are used instead of the globals',()=>{
 const set=vi.fn((_fn:()=>void,_ms:number)=>1 as unknown as ReturnType<typeof setTimeout>),clear=vi.fn()
 const s=createSampler(()=>{},{setTimeout:set,clearTimeout:clear})
 s.edit()
 expect(set.mock.calls.map(([,ms])=>ms).sort((a,b)=>a-b)).toEqual([350,1800])
 s.dispose()
 expect(clear).toHaveBeenCalled()
})
