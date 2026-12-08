import {useEffect,useState} from 'react'

type Theme='light'|'dark'
type Motion='high'|'low'

// Browser storage can be missing or throw (private modes, sandboxed previews): the choice then lasts for the visit.
function load<T extends string>(key:string,allowed:readonly T[]):T|null{
 try{const v=localStorage.getItem(key);return allowed.includes(v as T)?v as T:null}catch{return null}
}
function save(key:string,value:string){try{localStorage.setItem(key,value)}catch{/* keep it for this visit */}}
// Thin line icons drawn in the text colour, sized to the control text (not emoji).
const Sun=()=><svg className="icon icon-sun" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
 <circle cx="12" cy="12" r="4"/>
 <path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/>
</svg>
const Moon=()=><svg className="icon icon-moon" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
 <path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/>
</svg>
const prefers=(query:string)=>typeof window!=='undefined'&&typeof window.matchMedia==='function'&&window.matchMedia(query).matches

/** Light/dark (sun or moon) and animation level (high or low), set on <html> as data-theme and data-motion. */
export function Appearance(){
 const [theme,setTheme]=useState<Theme>(()=>load('theme',['light','dark'] as const)??(prefers('(prefers-color-scheme: dark)')?'dark':'light'))
 const [motion,setMotion]=useState<Motion>(()=>load('motion',['high','low'] as const)??(prefers('(prefers-reduced-motion: reduce)')?'low':'high'))
 useEffect(()=>{document.documentElement.dataset.theme=theme;save('theme',theme)},[theme])
 useEffect(()=>{document.documentElement.dataset.motion=motion;save('motion',motion)},[motion])
 const dark=theme==='dark'
 return <>
  <button type="button" className="theme-toggle" aria-label={dark?'Switch to light mode':'Switch to dark mode'} title={dark?'Switch to light mode':'Switch to dark mode'} onClick={()=>setTheme(dark?'light':'dark')}>{dark?<Moon/>:<Sun/>}</button>
  <button type="button" className="motion-toggle" aria-label={`Animations: ${motion}`} title="Animations" onClick={()=>setMotion(motion==='high'?'low':'high')}>{motion}</button>
 </>
}
