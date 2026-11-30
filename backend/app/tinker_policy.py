"""A constrained six-label policy using actual Tinker token likelihoods."""
import asyncio
import json
import math
import os
import time
from decimal import Decimal
import httpx
from .contracts import ACTIONS, Action, Decision, Scores, uid
from .budget import MODEL, bound_cost, load_prices
from .prompts import messages, parameter_messages


def normalize_scores(values, provenance='tinker'):
    if len(values) != len(ACTIONS) or any(v is None or not math.isfinite(v) or v > 1e-6 for v in values):
        raise ValueError('All six finite action log probabilities are required')
    peak=max(values)
    weights=[math.exp(v-peak) for v in values]
    total=sum(weights)
    mass=sum(math.exp(v) for v in values)
    if mass > 1.00001:
        raise ValueError('Candidate probabilities exceed one')
    return Scores(logprobs=dict(zip(ACTIONS,values)), probabilities=dict(zip(ACTIONS,[v/total for v in weights])), outside_mass=max(0,1-mass), provenance=provenance)


class TinkerPolicy:
    def __init__(self, transport):
        self.transport=transport

    async def decide(self,snapshot):
        started=time.monotonic()
        decision=Decision(snapshot=snapshot.model_copy(deep=True), provenance='tinker')
        try:
            if hasattr(self.transport, 'prepare'):
                await asyncio.wait_for(self.transport.prepare(),timeout=45)
            prefix=self.transport.prefix(snapshot)
            labels=self.transport.label_ids(prefix)
            decision.scores=normalize_scores(await self.transport.score(prefix,labels))
            index=max(range(6),key=lambda i:decision.scores.probabilities[ACTIONS[i]])
            decision.selected_action=ACTIONS[index]
            if index == 0:
                decision.action=Action(kind='idle')
            else:
                raw=await self.transport.parameters(snapshot,ACTIONS[index])
                params=json.loads(raw)
                if not isinstance(params,dict):
                    raise ValueError('Action parameters must be a JSON object')
                params.setdefault('kind',ACTIONS[index])
                decision.action=Action.model_validate(params)
                if decision.action.kind != decision.selected_action:
                    decision.action=None
                    raise ValueError('Parameter generation changed selected action')
        except Exception as exc:
            decision.action=None
            decision.outcome='failed'
            # Provider exception strings may contain credentials or request payloads.
            decision.reason=str(exc) if isinstance(exc,ValueError) and not isinstance(exc,json.JSONDecodeError) else f'{type(exc).__name__}: scoring or parameter generation unavailable'
        decision.latency_ms=(time.monotonic()-started)*1000
        return decision


class TinkerTransport:
    def __init__(self,store,max_usd: Decimal | None=None, timeout_s: float=45):
        self.store=store
        self.timeout_s=timeout_s
        self.uncertain=False
        self.max_usd=max_usd
        self.dispatched=Decimal(0)
        self.client=None
        self.tokenizer=None
        self.prices=None
        self.lock=asyncio.Lock()

    async def check_access(self):
        # A direct non-billable preflight avoids the SDK's billing retry loop.
        from tinker.lib.base_url import resolve_base_url
        url=resolve_base_url(None).rstrip('/')+'/api/v1/get_server_capabilities'
        async with httpx.AsyncClient(timeout=15) as client:
            response=await client.get(url,headers={'X-API-Key':os.environ['TINKER_API_KEY']})
        if response.status_code==402:
            raise ValueError('Tinker billing is blocked. Enable payment at https://tinker.thinkingmachines.ai/billing/balance')
        if response.status_code==401:
            raise ValueError('Tinker rejected the local API key; update TINKER_API_KEY')
        response.raise_for_status()

    async def prepare(self):
        if self.client is not None:
            return
        async with self.lock:
            if self.client is not None:
                return
            if not os.getenv('TINKER_API_KEY'):
                raise ValueError('Set TINKER_API_KEY locally to use live Tinker')
            if os.getenv('TINKER_MODEL',MODEL) != MODEL:
                raise ValueError(f'This baseline requires {MODEL}')
            import tinker
            from tinker.lib.retry_handler import RetryConfig
            await self.check_access()
            self.prices=await load_prices()
            service=await asyncio.to_thread(tinker.ServiceClient, api_key=os.environ['TINKER_API_KEY'])
            client=await service.create_sampling_client(base_model=MODEL,retry_config=RetryConfig(enable_retry_logic=False,enable_stuck_detection=False))
            tokenizer=await asyncio.to_thread(client.get_tokenizer)
            self.client,self.tokenizer=client,tokenizer

    def prefix(self,snapshot):
        text=self.tokenizer.apply_chat_template(messages(snapshot), tokenize=False, add_generation_prompt=True, enable_thinking=False)+'Action: '
        tokens=self.tokenizer.encode(text,add_special_tokens=False)
        if len(tokens)+1 > 8192:
            raise ValueError('Model input exceeds the 8,192 token limit')
        return tokens

    def label_ids(self,prefix):
        decoded=self.tokenizer.decode(prefix)
        ids=[]
        for i in range(6):
            candidate=self.tokenizer.encode(decoded+str(i),add_special_tokens=False)
            if candidate[:-1] != prefix or len(candidate) != len(prefix)+1:
                raise ValueError('Action labels are not single tokens at this boundary')
            ids.append(candidate[-1])
        if len(set(ids)) != 6:
            raise ValueError('Action labels must use distinct token IDs')
        return ids

    async def request(self,tokens,max_tokens,**kwargs):
        import tinker
        if self.uncertain:
            raise ValueError('Prior request has uncertain billing; restart only after checking the provider session')
        if len(tokens)>8192:
            raise ValueError('Model input exceeds the 8,192 token limit')
        upper=bound_cost(len(tokens),max_tokens,self.prices)
        if self.max_usd is not None and self.dispatched+upper > self.max_usd:
            raise ValueError('Probe cost sublimit reached')
        request_id=uid()
        self.store.reserve(request_id,upper)
        self.dispatched+=upper
        # Reservations remain conservative estimates: SDK token counts are not an invoice.
        try:
            return await asyncio.wait_for(self.client.sample(prompt=tinker.ModelInput.from_ints(tokens),num_samples=1,sampling_params=tinker.SamplingParams(max_tokens=max_tokens,temperature=0),**kwargs),timeout=self.timeout_s)
        except (TimeoutError, asyncio.CancelledError):
            self.uncertain=True
            raise

    async def score(self,prefix,labels):
        import tinker
        tokens=prefix+[labels[0]]
        rows=len(prefix)
        target=tinker.TensorData(data=labels,dtype='int64',shape=[rows,6],sparse_crow_indices=[0]*rows+[6],sparse_col_indices=list(range(6)))
        result=await self.request(tokens,1,include_prompt_logprobs=True,target_prompt_logprobs=target)
        values=result.target_prompt_logprobs
        if values is None:
            raise ValueError('Tinker did not return targeted action scores')
        if values.shape != [rows,6]:
            raise ValueError('Unexpected targeted-score shape')
        if values.sparse_crow_indices is None:
            return [float(v) for v in values.data[-6:]]
        # Decode just the requested CSR row; TensorData.to_numpy() needs PyTorch
        # for sparse data, which this inference-only client does not require.
        begin,end=values.sparse_crow_indices[-2:]
        scores=[None]*6
        for column,value in zip(values.sparse_col_indices[begin:end],values.data[begin:end]):
            if not 0<=column<6 or scores[column] is not None:
                raise ValueError('Invalid targeted-score columns')
            scores[column]=float(value)
        if any(v is None for v in scores):
            raise ValueError('Tinker omitted one or more action labels')
        return scores

    async def parameters(self,snapshot,selected_action):
        text=self.tokenizer.apply_chat_template(parameter_messages(snapshot,selected_action),tokenize=False,add_generation_prompt=True,enable_thinking=False)
        tokens=self.tokenizer.encode(text,add_special_tokens=False)
        result=await self.request(tokens,256)
        sequence=result.sequences[0]
        if sequence.stop_reason != 'stop':
            raise ValueError('Action parameters were truncated')
        raw=self.tokenizer.decode(sequence.tokens,skip_special_tokens=True).strip()
        if raw.startswith('```'):
            raw=raw.removeprefix('```json').removeprefix('```').removesuffix('```').strip()
        return raw
