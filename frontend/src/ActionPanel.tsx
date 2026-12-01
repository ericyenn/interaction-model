import {ACTIONS,DISPLAY_NAME,type Decision} from './contracts'

const percent=(p:number|undefined)=>typeof p==='number'&&Number.isFinite(p)?`${(p*100).toFixed(1)}%`:'—'
const PROVENANCE={fixture:'example',tinker:'trained checkpoint'} as const
const QUIET=new Set(['executed','waiting','pending'])

/** The latest decision's probability for each of the six actions. */
export function ActionPanel({decision}:{decision:Decision|undefined}){
 const scores=decision?.scores??null
 const note=decision&&!QUIET.has(decision.outcome)&&decision.reason?`${decision.outcome}: ${decision.reason}`:''
 return <section className="actions" aria-labelledby="actions-heading">
  <h2 id="actions-heading" className="visually-hidden">Next action</h2>
  <p className="actions-provenance">{scores?PROVENANCE[scores.provenance]:''}</p>
  <ol className="action-list">{ACTIONS.map(name=>{
   const p=scores?.probabilities[name]
   const chosen=decision?.selected_action===name
   const width=typeof p==='number'&&Number.isFinite(p)?Math.min(100,Math.max(0,p*100)):0
   return <li key={name} className={chosen?'action-row chosen':'action-row'} aria-current={chosen?'true':undefined}>
    <span className="action-name" data-testid="action-name">{DISPLAY_NAME[name]}</span>
    <span className="action-percent" data-testid="action-percent">{percent(p)}</span>
    <span className="action-bar" aria-hidden="true"><span style={{width:`${width}%`}}/></span>
   </li>
  })}</ol>
  {note&&<p className="actions-note">{note}</p>}
 </section>
}
