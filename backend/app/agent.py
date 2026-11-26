"""The v3 answer agent: each delegate task is answered in one sentence by a fast base model on Tinker.

It replaces Brave search for v3 (the trained model reads one answer sentence per lookup, as in
training). "not found", an empty reply or any error makes the lookup `failed`, which the
controller ignores (no stream event, no decision). Spend goes through TinkerTransport.request.
"""
import asyncio
import importlib
import os

from .budget import TRAINED_BASE_MODEL, load_prices
from .contracts import Tool
from .tinker_policy import TinkerTransport
from .trained_policy import get_renderer, safe_reason

ANSWER_MAX_TOKENS = 80
ANSWER_TIMEOUT_S = 20
SYSTEM = ('You answer lookup requests for a writing assistant. Reply with one short sentence that states the answer. '
          'Use only facts you are confident about. If you do not know, reply exactly: not found')


def answer_model() -> str:
    return os.getenv('ANSWER_MODEL', TRAINED_BASE_MODEL)


def prompt_messages(task: str) -> list[dict]:
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': task}]


class AnswerAgent(TinkerTransport):
    def __init__(self, store, **kwargs):
        super().__init__(store, timeout_s=ANSWER_TIMEOUT_S, **kwargs)
        self.renderer = None
        self.stop_ids: set[int] = set()

    async def prepare(self):
        if self.client is not None:
            return
        async with self.lock:
            if self.client is not None:
                return
            if not os.getenv('TINKER_API_KEY'):
                raise ValueError('Set TINKER_API_KEY locally to use live Tinker')
            model = answer_model()
            for name in ('tinker.lib.retry_handler', 'tinker.lib.base_url'):
                await asyncio.to_thread(importlib.import_module, name)
            import tinker
            from tinker.lib.retry_handler import RetryConfig
            await self.check_access()
            self.prices = await load_prices(model)
            renderer = await asyncio.to_thread(get_renderer, model)
            service = await asyncio.to_thread(tinker.ServiceClient, api_key=os.environ['TINKER_API_KEY'])
            client = await service.create_sampling_client(
                base_model=model, retry_config=RetryConfig(enable_retry_logic=False, enable_stuck_detection=False))
            self.renderer, self.tokenizer = renderer, renderer.tokenizer
            self.stop_ids = set(renderer.get_stop_sequences())
            self.client = client

    async def answer(self, task: str) -> str:
        await asyncio.wait_for(self.prepare(), timeout=45)
        tokens = self.renderer.build_generation_prompt(prompt_messages(task)).to_ints()
        result = await self.request(tokens, ANSWER_MAX_TOKENS)
        generated = list(result.sequences[0].tokens)
        stop = next((i for i, t in enumerate(generated) if t in self.stop_ids), None)
        return self.tokenizer.decode(generated[:stop] if stop is not None else generated, skip_special_tokens=True).strip()

    async def search(self, tool: Tool) -> Tool:
        """Same interface as SearchAdapter.search: the tool, now ready (with `answer`) or failed."""
        try:
            text = await self.answer(tool.query)
        except Exception as exc:
            return tool.model_copy(update=dict(state='failed', provenance='model', reason=safe_reason(exc)))
        if not text or text.lower().lstrip('"\'').startswith('not found'):
            return tool.model_copy(update=dict(state='failed', provenance='model', reason='not found'))
        return tool.model_copy(update=dict(state='ready', provenance='model', answer=text[:1000]))
