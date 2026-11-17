import math
import pytest
from app.contracts import Snapshot
from app.tinker_policy import normalize_scores, TinkerPolicy


def test_scores_keep_outside_mass():
    scores=normalize_scores([math.log(.25),math.log(.1),math.log(.05),math.log(.05),math.log(.025),math.log(.025)])
    assert scores.probabilities['idle'] == pytest.approx(.5)
    assert sum(scores.probabilities.values()) == pytest.approx(1)
    assert scores.outside_mass == pytest.approx(.5)


@pytest.mark.parametrize('values',[[0]*5,[0,0,0,0,0,float('nan')],[0,0,0,0,0,None]])
def test_missing_or_nonfinite_scores_cannot_become_zero(values):
    with pytest.raises(ValueError): normalize_scores(values)


class Transport:
    def prefix(self,snapshot): return [101,102]
    def label_ids(self,prefix): return [10,11,12,13,14,15]
    async def score(self,prefix,labels):
        assert prefix == [101,102]
        assert labels == [10,11,12,13,14,15]
        return [math.log(.01),math.log(.8),math.log(.01),math.log(.01),math.log(.01),math.log(.01)]
    async def parameters(self,snapshot,selected_action):
        assert snapshot.text == 'um' and selected_action == 'mark'
        return '{"kind":"mark","start":0,"end":2,"quote":"um","category":"filler"}'


async def test_chosen_action_is_scored_then_parameters_are_bound_to_it():
    decision=await TinkerPolicy(Transport()).decide(Snapshot(text='um',prompt='Underline filler words'))
    assert decision.selected_action == 'mark'
    assert decision.action.kind == 'mark'
    assert decision.scores.provenance == 'tinker'


async def test_parameter_response_cannot_change_action():
    class Wrong(Transport):
        async def parameters(self,*args): return '{"kind":"respond","text":"oops"}'
    decision=await TinkerPolicy(Wrong()).decide(Snapshot())
    assert decision.action is None
    assert decision.selected_action == 'mark'
    assert decision.outcome == 'failed'


async def test_truncated_json_never_becomes_action():
    class Truncated(Transport):
        async def parameters(self,*args): return '{"kind":"mark"'
    decision=await TinkerPolicy(Truncated()).decide(Snapshot())
    assert decision.action is None and decision.outcome == 'failed'


async def test_prepare_uses_supported_service_constructor(monkeypatch,tmp_path):
    import tinker
    from app.store import Store
    from app.tinker_policy import TinkerTransport
    from decimal import Decimal
    import app.tinker_policy as module
    monkeypatch.setenv('TINKER_API_KEY','tml-test-placeholder')
    class Sampler:
        def get_tokenizer(self): return 'tokenizer'
    sampler=Sampler()
    class Service:
        def __init__(self, *, api_key):
            if api_key!='tml-test-placeholder': raise AssertionError('Unexpected test credential')
        async def create_sampling_client(self, *, base_model, retry_config):
            assert base_model=='Qwen/Qwen3.5-4B'
            assert not retry_config.enable_retry_logic
            return sampler
    async def prices(): return (Decimal('.33'),Decimal('1.005'))
    async def access(self): pass
    monkeypatch.setattr(tinker,'ServiceClient',Service)
    monkeypatch.setattr(module,'load_prices',prices)
    monkeypatch.setattr(TinkerTransport,'check_access',access)
    transport=TinkerTransport(Store(tmp_path/'state.sqlite'))
    await transport.prepare()
    assert transport.client is sampler
    assert transport.tokenizer=='tokenizer'


async def test_billing_block_is_reported_before_creating_sampler(monkeypatch,tmp_path):
    import tinker,httpx
    from app.store import Store
    from app.tinker_policy import TinkerTransport
    monkeypatch.setenv('TINKER_API_KEY','tml-test-placeholder')
    import app.tinker_policy as module
    native=httpx.AsyncClient
    def response(request):
        if request.url.path.endswith('/api/v1/get_server_capabilities'):
            return httpx.Response(402,json={'detail':'Access is blocked due to billing status'})
        return httpx.Response(200,json=[{'tinker_id':'Qwen/Qwen3.5-4B','prefill':'$0.33','sample':'$1.005'}])
    def async_client(**kwargs):
        return native(**kwargs,transport=httpx.MockTransport(response))
    def forbidden_sampler(**kwargs):
        raise AssertionError('No sampling session should start while billing is blocked')
    monkeypatch.setattr(httpx,'AsyncClient',async_client)
    monkeypatch.setattr(tinker,'ServiceClient',forbidden_sampler)
    store=Store(tmp_path/'state.sqlite')
    decision=await TinkerPolicy(TinkerTransport(store)).decide(Snapshot())
    assert decision.outcome=='failed'
    assert 'billing' in decision.reason.lower()
    assert 'billing/balance' in decision.reason
    assert store.usage()['committed_usd']==0


async def test_target_scoring_uses_sparse_rows_without_negative_ids(tmp_path):
    import tinker
    from types import SimpleNamespace
    from app.tinker_policy import TinkerTransport
    from app.store import Store
    class SparseTransport(TinkerTransport):
        async def request(self,tokens,max_tokens,**kwargs):
            target=kwargs['target_prompt_logprobs']
            assert target.shape==[3,6]
            assert target.sparse_crow_indices==[0,0,0,6]
            assert target.sparse_col_indices==[0,1,2,3,4,5]
            assert target.data==[10,11,12,13,14,15]
            assert tokens==[101,102,103,10]
            return SimpleNamespace(target_prompt_logprobs=tinker.TensorData(data=[-3.,-.2,-4.,-5.,-6.,-7.],dtype='float32',shape=[3,6],sparse_crow_indices=[0,0,0,6],sparse_col_indices=[0,1,2,3,4,5]))
    transport=SparseTransport(Store(tmp_path/'state.sqlite'))
    values=await transport.score([101,102,103],[10,11,12,13,14,15])
    assert values==pytest.approx([-3.,-.2,-4.,-5.,-6.,-7.])


async def test_nonobject_parameter_json_is_a_clear_failed_decision():
    class Number(Transport):
        async def parameters(self,*args): return '5'
    decision=await TinkerPolicy(Number()).decide(Snapshot(text='um',prompt='Underline filler words'))
    assert decision.action is None
    assert 'JSON object' in decision.reason


async def test_parameter_stage_has_an_explicit_json_only_prompt(tmp_path):
    import json
    from types import SimpleNamespace
    from app.store import Store
    from app.tinker_policy import TinkerTransport
    class Tokenizer:
        def apply_chat_template(self,messages,**kwargs):
            assert 'JSON object' in messages[0]['content']
            payload=json.loads(messages[-1]['content'])
            assert payload['selected_action']=='mark'
            assert payload['state']['text']=='um'
            return 'parameter-chat'
        def encode(self,text,**kwargs):
            assert text=='parameter-chat'
            return [201,202]
        def decode(self,tokens,**kwargs): return '{"kind":"mark","start":0,"end":2,"quote":"um","category":"filler"}'
    class TransportOnly(TinkerTransport):
        async def request(self,tokens,max_tokens,**kwargs):
            assert tokens==[201,202] and max_tokens==256
            return SimpleNamespace(sequences=[SimpleNamespace(stop_reason='stop',tokens=[301])])
    transport=TransportOnly(Store(tmp_path/'state.sqlite'))
    transport.tokenizer=Tokenizer()
    raw=await transport.parameters(Snapshot(text='um',prompt='Underline filler words'),'mark')
    assert json.loads(raw)['quote']=='um'
