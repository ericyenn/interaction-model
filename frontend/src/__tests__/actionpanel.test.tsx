import {render,screen,within} from '@testing-library/react'
import {expect,test} from 'vitest'
import {ActionPanel} from '../ActionPanel'
import type {Decision} from '../contracts'

const probabilities={idle:.2,mark:.654,delegate:.05,skip:.03,respond:.026,backchannel:.04}
function decision(overrides:Partial<Decision>={}):Decision{
 return {id:'d1',snapshot:{} as Decision['snapshot'],scores:{logprobs:{idle:-1.6,mark:-.42,delegate:-3,skip:-3.5,respond:-3.65,backchannel:-3.2},probabilities,outside_mass:0,provenance:'fixture'},selected_action:'mark',action:null,outcome:'executed',reason:'',latency_ms:3,provenance:'fixture',...overrides}
}
const rows=()=>screen.getAllByRole('listitem')

test('six rows in the training order with one-decimal percentages',()=>{
 render(<ActionPanel decision={decision()}/>)
 expect(rows().map(r=>within(r).getByTestId('action-name').textContent)).toEqual(['idle','annotate','lookup','skip','speak','backchannel'])
 expect(rows().map(r=>within(r).getByTestId('action-percent').textContent)).toEqual(['20.0%','65.4%','5.0%','3.0%','2.6%','4.0%'])
})

test('the chosen row is marked current and only that row',()=>{
 render(<ActionPanel decision={decision()}/>)
 const current=rows().filter(r=>r.getAttribute('aria-current')==='true')
 expect(current).toHaveLength(1)
 expect(current[0]).toHaveTextContent('annotate')
 expect(current[0]).toHaveClass('chosen')
})

test('an em dash in every row when there is no decision or no scores',()=>{
 const {rerender}=render(<ActionPanel decision={undefined}/>)
 expect(rows()).toHaveLength(6)
 expect(rows().map(r=>within(r).getByTestId('action-percent').textContent)).toEqual(Array(6).fill('—'))
 rerender(<ActionPanel decision={decision({scores:null,selected_action:null,outcome:'failed',reason:'RuntimeError: scoring unavailable',provenance:'tinker'})}/>)
 expect(rows().map(r=>within(r).getByTestId('action-percent').textContent)).toEqual(Array(6).fill('—'))
 expect(screen.queryByText('0.0%')).not.toBeInTheDocument()
 expect(screen.getByText(/scoring unavailable/)).toBeVisible()
})

test('a missing probability for one action shows an em dash, not zero',()=>{
 const partial={...probabilities} as Record<string,number>;delete partial.skip
 render(<ActionPanel decision={decision({scores:{...decision().scores!,probabilities:partial as typeof probabilities}})}/>)
 expect(within(rows()[3]).getByTestId('action-percent').textContent).toBe('—')  // skip is row 3 now
})

test('fixture scores are labeled as an example; trained scores are not',()=>{
 const {rerender}=render(<ActionPanel decision={decision()}/>)
 expect(screen.getByText('example')).toBeVisible()
 rerender(<ActionPanel decision={decision({provenance:'tinker',scores:{...decision().scores!,provenance:'tinker'}})}/>)
 expect(screen.queryByText('example')).not.toBeInTheDocument()
})
