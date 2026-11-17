import asyncio
import importlib.util
import pytest
from app.contracts import Action, Decision, Source, Tool, Snapshot
from app.controller import Controller
from app.store import Store
from app.main import validate_export


def test_live_chat_template_dependency_is_installed():
    assert importlib.util.find_spec('jinja2') is not None
    from transformers.utils.chat_template_utils import _compile_jinja_template
    template=_compile_jinja_template('{{ messages[0]["content"] }}')
    assert template.render(messages=[{'content':'hello'}])=='hello'


class SearchPolicy:
    async def decide(self,s):
        return Decision(snapshot=s,selected_action='delegate',action=Action(kind='delegate',query='same unresolved fact'))


class FailedSearch:
    async def search(self,t): return t.model_copy(update={'state':'failed','reason':'Unavailable'})


async def test_failed_search_cannot_restart_automatically_or_repeat_same_query(tmp_path):
    c=Controller(Store(tmp_path/'state.sqlite'),policy=SearchPolicy(),search=FailedSearch())
    await c.input(text='missing fact',revision=1)
    await c.step()
    await asyncio.gather(*c.tool_tasks)
    await c.step()
    assert len(c.state['snapshot']['tools'])==1
    assert c.state['decisions'][-1]['outcome']=='blocked'
    await c.close()


async def test_distinct_searches_have_a_per_context_iteration_cap(tmp_path):
    c=Controller(Store(tmp_path/'state.sqlite'),search=FailedSearch())
    for i in range(5):
        action=Action(kind='delegate',query=f'question {i}')
        d=Decision(snapshot=Snapshot.model_validate(c.state['snapshot']),action=action,selected_action='delegate')
        record=d.model_dump();c.state['decisions'].append(record)
        try: await c.execute(d,record,True)
        except ValueError: pass
        await asyncio.gather(*c.tool_tasks)
    assert len(c.state['snapshot']['tools'])<=3
    await c.close()


async def test_lookup_removed_while_pending_cannot_publish_a_fact(tmp_path):
    started=asyncio.Event();release=asyncio.Event()
    class SlowSearch:
        async def search(self,t):
            started.set();await release.wait()
            return t.model_copy(update=dict(state='ready',sources=[Source(id='src',url='https://example.com',title='source',excerpt='A fact.')]))
    c=Controller(Store(tmp_path/'state.sqlite'),search=SlowSearch())
    await c.input(text='An unresolved question',revision=1)
    tool=Tool(query='question',context_text='An unresolved question',context_revision=1)
    c.state['snapshot']['tools'].append(tool.model_dump())
    task=asyncio.create_task(c.lookup(tool));await started.wait()
    await c.input(text='A completely new topic',revision=2)
    release.set();await task
    assert c.state['snapshot']['tools'][0]['state']=='skipped'
    assert not c.state['cards']
    await c.close()


def test_import_returns_normalized_models_not_original_partial_dicts():
    raw={'schema_version':1,'session':{'id':'s','source':'fixture','snapshot':{},'decisions':[{'snapshot':{}}],'cards':[]},'events':[]}
    result=validate_export(raw)
    d=result['session']['decisions'][0]
    assert d['latency_ms']==0
    assert d['snapshot']['tools']==[]
    assert result['session']['snapshot']['tools']==[]


@pytest.mark.parametrize('quote,replacement',[('um hello','unrelated prose'),('um ','unrelated prose'),('hello','')])
async def test_document_edits_are_never_executed_even_with_a_remove_instruction_in_the_box(tmp_path,quote,replacement):
    c=Controller(Store(tmp_path/'state.sqlite'))
    text='Remove filler words\num hello'
    await c.input(text=text,revision=1)
    start=text.index(quote)
    action=Action(kind='integrate',destination='document',start=start,end=start+len(quote),quote=quote,replacement=replacement,category='filler')
    d=Decision(snapshot=Snapshot.model_validate(c.state['snapshot']),action=action,selected_action='integrate')
    record=d.model_dump();c.state['decisions'].append(record)
    with pytest.raises(ValueError): await c.execute(d,record,True)
    assert not c.state['effects']
    await c.close()


async def test_provider_deadline_retains_cost_and_blocks_another_unknown_billed_request(tmp_path):
    from decimal import Decimal
    from app.tinker_policy import TinkerTransport
    class StalledClient:
        async def sample(self,**kwargs): await asyncio.sleep(60)
    store=Store(tmp_path/'state.sqlite')
    transport=TinkerTransport(store,timeout_s=.01)
    transport.client=StalledClient();transport.prices=(Decimal('.33'),Decimal('1.005'))
    with pytest.raises(TimeoutError): await transport.request([1,2],1)
    assert store.usage()['reserved_usd']>0
    with pytest.raises(ValueError,match='uncertain'): await transport.request([1,2],1)
