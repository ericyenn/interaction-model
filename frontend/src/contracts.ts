// Mirrors backend/app/contracts.py (SessionRecord and the models it holds) as the session JSON arrives.
export const ACTIONS = ['idle','mark','delegate','skip','respond','backchannel'] as const  // the scored names (v4)
export type ScoredName = typeof ACTIONS[number]
// What the page calls each action. The model's JSON keeps the names it was trained on (mark, delegate, respond).
export const DISPLAY_NAME: Record<ScoredName,string> = {idle:'idle',mark:'annotate',delegate:'lookup',skip:'skip',respond:'speak',backchannel:'backchannel'}
export type ActionName = ScoredName | 'integrate'  // integrate: fixture demo and recorded sessions only
export interface Action {kind:ActionName; destination?:'document'|'card'|null; start?:number|null; end?:number|null; quote:string; category:string; replacement:string; query:string; lookup_id:string; source_id:string; text:string; reason:string}
export interface Source {id:string; title:string; url:string; excerpt:string}
export interface Tool {id:string;query:string;state:'pending'|'ready'|'failed'|'skipped'|'surfaced';sources:Source[];reason:string;provenance:'fixture'|'brave'|'model';answer?:string;context_revision:number;context_prompt_version:number;context_text:string}
export interface Suppression {start:number;end:number;quote:string;prompt_version:number}
// prompt and prompt_version are legacy and inert: the page always sends '' and 0.
export interface Snapshot {session_id:string;event_id:number;revision:number;prompt_version:number;generation:number;text:string;prompt:string;typing:boolean;mode:'live'|'paused';tools:Tool[];marks:Action[];undo_suppressions:Suppression[];answered_prompt_version:number|null}
export interface Scores {logprobs:Record<ScoredName,number>;probabilities:Record<ScoredName,number>;outside_mass:number;provenance:'fixture'|'tinker'}
export interface Decision {id:string;snapshot:Snapshot;scores:Scores|null;selected_action:ActionName|null;action:Action|null;outcome:string;reason:string;latency_ms:number;provenance:'fixture'|'tinker'}
export interface Effect {id:string;decision_id:string;revision:number;prompt_version:number;generation:number;action:Action;manual:boolean}
export interface Ack {applied:boolean;resulting_revision:number;reason:string}
export interface Card {id:string;text:string;source?:Source|null;query?:string;kind?:'reply'|'backchannel'|'';emotion?:string;level?:number|null;group?:string}
export interface Session {id:string;source:'fixture'|'tinker';snapshot:Snapshot;decisions:Decision[];effects:Effect[];cards:Card[];status:string;busy:boolean;last_event:number;stream:Record<string,unknown>}
