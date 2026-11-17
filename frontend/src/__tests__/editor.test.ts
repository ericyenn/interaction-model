import {createElement} from 'react'
import {render,waitFor} from '@testing-library/react'
import {test,expect,vi} from 'vitest'
import {checkEffect,DocumentEditor} from '../DocumentEditor'
import type {Effect} from '../contracts'
const effect={id:'e',decision_id:'d',revision:1,prompt_version:1,generation:0,manual:true,action:{kind:'integrate',destination:'document',start:10,end:13,quote:'um ',replacement:''}} as Effect
const current={text:'😀 um and um hello',revision:1,prompt_version:1,generation:0,mode:'paused',typing:false} as const

test('an exact UTF-16 range targets the second occurrence after an emoji',()=>{
 expect(checkEffect(effect,current,new Set())).toBeNull()
 expect(checkEffect({...effect,action:{...effect.action,start:1,end:4}},current,new Set())).toMatch(/span/i)
})
test('stale duplicate and typing effects cannot edit',()=>{
 expect(checkEffect(effect,{...current,revision:2},new Set())).toMatch(/changed/i)
 expect(checkEffect(effect,current,new Set(['e']))).toMatch(/duplicate/i)
 expect(checkEffect(effect,{...current,typing:true},new Set())).toMatch(/typing/i)
 expect(checkEffect({...effect,manual:false},current,new Set())).toMatch(/paused/i)
})

// One box: the page always sends prompt_version 0, so marks carry prompt_version 0 too.
const mark={id:'m',decision_id:'d',revision:1,prompt_version:0,generation:0,manual:false,action:{kind:'mark',destination:null,start:10,end:12,quote:'um',category:'filler',replacement:''}} as Effect
const live={text:'😀 um and um hello',revision:1,prompt_version:0,generation:0,mode:'live',typing:true} as const

test('a live mark lands while the writer is still typing',()=>{
 expect(checkEffect(mark,live,new Set())).toBeNull()
 expect(checkEffect(mark,{...live,mode:'paused'},new Set())).toMatch(/paused/i)
})

test('the editor underlines an accepted mark and acknowledges it',async()=>{
 const onAck=vi.fn()
 const props={...live,typing:false,initial_marks:[],effects:[mark],onChange:()=>{},onAck}
 const {container}=render(createElement(DocumentEditor,props))
 await waitFor(()=>expect(onAck).toHaveBeenCalledWith('m',expect.objectContaining({applied:true,resulting_revision:1})))
 const marks=container.querySelectorAll('.model-mark')
 expect(marks).toHaveLength(1)
 expect(marks[0].textContent).toBe('um')
})

test('a mark decided on an older revision still lands when its span matches',()=>{
 expect(checkEffect(mark,{...live,revision:5},new Set())).toBeNull()
 expect(checkEffect(mark,{...live,revision:5,text:'😀 um and uh hello'},new Set())).toMatch(/span/i)
 expect(checkEffect(mark,{...live,revision:5,generation:1},new Set())).toMatch(/changed/i)
 expect(checkEffect(effect,{...current,revision:2},new Set())).toMatch(/changed/i)
})

test('the editor acknowledges a stale-revision mark with its own current revision',async()=>{
 const onAck=vi.fn()
 const props={...live,revision:4,typing:false,initial_marks:[],effects:[mark],onChange:()=>{},onAck}
 render(createElement(DocumentEditor,props))
 await waitFor(()=>expect(onAck).toHaveBeenCalledWith('m',expect.objectContaining({applied:true,resulting_revision:4})))
})
