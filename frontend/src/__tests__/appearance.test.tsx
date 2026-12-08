import {fireEvent,render,screen} from '@testing-library/react'
import {beforeEach,expect,test} from 'vitest'
import {Appearance} from '../Appearance'

const root=()=>document.documentElement
beforeEach(()=>{localStorage.clear();root().removeAttribute('data-theme');root().removeAttribute('data-motion')})

test('the theme button shows a sun in light mode and a moon in dark mode, and switches the page',()=>{
 render(<Appearance/>)
 const theme=screen.getByRole('button',{name:/switch to dark mode/i})
 expect(theme.querySelector('svg.icon-sun')).not.toBeNull()
 expect(theme).toHaveTextContent('')
 expect(root().dataset.theme).toBe('light')
 fireEvent.click(theme)
 expect(root().dataset.theme).toBe('dark')
 expect(screen.getByRole('button',{name:/switch to light mode/i}).querySelector('svg.icon-moon')).not.toBeNull()
})

test('the animations button says high or low and switches motion off and on',()=>{
 render(<Appearance/>)
 const motion=screen.getByRole('button',{name:/animations/i})
 expect(motion).toHaveTextContent(/^high$/)
 expect(root().dataset.motion).toBe('high')
 fireEvent.click(motion)
 expect(motion).toHaveTextContent(/^low$/)
 expect(root().dataset.motion).toBe('low')
})

test('both choices are remembered across reloads',()=>{
 const {unmount}=render(<Appearance/>)
 fireEvent.click(screen.getByRole('button',{name:/switch to dark mode/i}))
 fireEvent.click(screen.getByRole('button',{name:/animations/i}))
 unmount()
 render(<Appearance/>)
 expect(screen.getByRole('button',{name:/switch to light mode/i}).querySelector('svg.icon-moon')).not.toBeNull()
 expect(screen.getByRole('button',{name:/animations/i})).toHaveTextContent('low')
})
