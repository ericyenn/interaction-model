import {test,expect,type Page} from '@playwright/test'

// Fixture mode: deterministic example decisions, no network model calls.
const INSTRUCTION='underline filler words'
const doc=(page:Page)=>page.getByRole('textbox',{name:'Document'})
const button=(page:Page,name:string)=>page.getByRole('button',{name,exact:true})
const row=(page:Page,name:string)=>page.getByRole('listitem').filter({has:page.getByTestId('action-name').getByText(name,{exact:true})})
const marks=(page:Page)=>page.locator('.model-mark')

/** Types at the end of the box, then waits for the typing-pause event (1.8 s) to reach the server. */
async function type(page:Page,text:string){
 const last=text.split('\n').at(-1)!
 const paused=page.waitForResponse(r=>{const b=r.request().postDataJSON();return r.url().endsWith('/events')&&r.ok()&&b?.typing===false&&b.text.endsWith(last)})
 await doc(page).click()
 await page.keyboard.press('ControlOrMeta+End')
 const lines=text.split('\n')
 for(const [i,line] of lines.entries()){if(i)await page.keyboard.press('Enter');await page.keyboard.type(line)}
 await paused
}
async function step(page:Page){
 const done=page.waitForResponse(r=>r.url().endsWith('/step')&&r.ok())
 await button(page,'Step').click()
 await done
}
async function expectChosen(page:Page,name:string){
 await expect(page.locator('[aria-current="true"]')).toHaveCount(1)
 await expect(row(page,name)).toHaveAttribute('aria-current','true')
}

test.beforeEach(async({page})=>{
 await page.goto('/')
 await expect(page.getByRole('combobox',{name:'Model source'})).toHaveValue('fixture')
 await expect(button(page,'Step')).toBeEnabled()
})

test('an instruction and text in one box: Step marks the filler word and shows percentages',async({page})=>{
 await type(page,`${INSTRUCTION}\nThis is basically a test.`)
 await step(page)
 await expect(marks(page)).toHaveCount(1)
 await expect(marks(page)).toHaveText('basically')
 await expectChosen(page,'mark')
 await expect(row(page,'mark').getByTestId('action-percent')).toHaveText(/^\d{1,3}\.\d%$/)
 await expect(page.getByText('example',{exact:true})).toBeVisible()
 await expect(page.getByRole('status')).toHaveText('Paused · marked “basically”')
})

test('Live follows typing without Step, and Step is disabled while live',async({page})=>{
 await button(page,'Live').click()
 await expect(button(page,'Live')).toHaveAttribute('aria-pressed','true')
 await expect(button(page,'Step')).toBeDisabled()
 await type(page,`${INSTRUCTION}\nThis is basically a live test.`)
 await expect(marks(page)).toHaveText('basically')
 await expectChosen(page,'mark')
})

test('Live marks land while the writer keeps typing',async({page})=>{
 await button(page,'Live').click()
 await doc(page).click()
 await page.keyboard.type(INSTRUCTION)
 await page.keyboard.press('Enter')
 await page.keyboard.type('This is basically')
 // About six seconds of steady typing with no pause: decisions are taken on older revisions.
 let finished=false
 const typing=page.keyboard.type(' a sentence that keeps going on and on for quite a while longer',{delay:100}).then(()=>{finished=true})
 await expect(marks(page)).toHaveText('basically',{timeout:6000})
 expect(finished).toBe(false)
 await typing
 await expect(marks(page)).toHaveCount(1)
})

test('Pause stops automatic marks until Step',async({page})=>{
 await button(page,'Live').click()
 await type(page,`${INSTRUCTION}\nThis is basically a test.`)
 await expect(marks(page)).toHaveCount(1)
 await button(page,'Pause').click()
 await expect(button(page,'Pause')).toHaveAttribute('aria-pressed','true')
 await expect(button(page,'Step')).toBeEnabled()
 await type(page,' It actually works.')
 await expect(marks(page)).toHaveCount(1)
 await step(page)
 await expect(marks(page)).toHaveCount(2)
 await expect(marks(page).nth(1)).toHaveText('actually')
})

test('reload restores marks',async({page})=>{
 await type(page,`${INSTRUCTION}\nThis is basically a test.`)
 await step(page)
 await expect(marks(page)).toHaveText('basically')
 await page.reload()
 await expect(doc(page)).toContainText('This is basically a test.')
 await expect(marks(page)).toHaveText('basically')
 await expectChosen(page,'mark')
})

test('a quoted instruction is not followed',async({page})=>{
 await type(page,'He said "underline filler words" basically.')
 await step(page)
 await expectChosen(page,'idle')
 await expect(marks(page)).toHaveCount(0)
 await expect(page.getByRole('status')).toHaveText('Paused')
})

test('typing after a mark, then Undo, keeps exactly one mark',async({page})=>{
 await type(page,`${INSTRUCTION}\nThis is basically a test.`)
 await step(page)
 await expect(marks(page)).toHaveText('basically')
 const marked=(await doc(page).textContent())!
 await type(page,' More words.')
 await expect(doc(page)).toContainText('More words.')
 const undone=page.waitForResponse(r=>r.url().endsWith('/events')&&r.ok()&&r.request().postDataJSON()?.text===`${INSTRUCTION}\nThis is basically a test.`)
 await page.keyboard.press('ControlOrMeta+z')
 await undone
 await expect(doc(page)).toHaveText(marked)
 await expect(marks(page)).toHaveText('basically')
 await step(page)
 await expectChosen(page,'idle')
 await expect(marks(page)).toHaveCount(1)
})

test('Step on an empty box is an idle decision with no mark',async({page})=>{
 await step(page)
 await expectChosen(page,'idle')
 await expect(marks(page)).toHaveCount(0)
 await expect(page.getByRole('status')).toHaveText('Nothing to read yet')
})
