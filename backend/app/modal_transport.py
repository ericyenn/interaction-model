"""The trained interaction model served on Modal (SGLang), as a drop-in for TrainedTransport.

Same prompt as Tinker: the app renders the token ids itself (`prefix`) and sends `input_ids` to SGLang's
native `/generate`, never chat messages. One request per decision: it returns the greedy JSON and the
first output token's top-20 logprobs, from which the action names are scored. TrainedPolicy's v3 path
calls `score_names` and `generate` concurrently on the same prefix; both share that one request.
Runbook: serving/README.md. Modal bills GPU time, so no per-request spend is reserved here.
"""
import asyncio
import os
import time
from types import SimpleNamespace

import httpx

from .budget import TRAINED_BASE_MODEL
from .trained_policy import MARK_MAX_TOKENS, TrainedTransport, first_token_labels, get_renderer

BACKENDS = ('tinker', 'modal')
MISSING_LOGPROB = -30.0  # an action name outside the top-k: effectively never chosen
TOP_K = 20
REQUEST_TIMEOUT_S = 30
WARM_TIMEOUT_S = 600  # a cold Modal replica loads the model for several minutes
HEALTH_RETRY_S = 5
_ENV = ('MODAL_URL', 'MODAL_KEY', 'MODAL_SECRET')


def inference_backend() -> str:
    value = os.getenv('INFERENCE_BACKEND', 'tinker')
    if value not in BACKENDS:
        raise ValueError(f'INFERENCE_BACKEND must be one of {BACKENDS}, got {value!r}')
    return value


class ModalTransport(TrainedTransport):
    prepare_timeout_s = WARM_TIMEOUT_S + 30  # a cold replica takes minutes; decisions wait for it instead of failing

    def __init__(self, store, http_transport: httpx.AsyncBaseTransport | None = None, **kwargs):
        super().__init__(store, **kwargs)
        self._http_transport = http_transport  # tests inject httpx.MockTransport
        self._calls: dict[tuple, asyncio.Task] = {}

    async def prepare(self):
        if self.client is not None:
            return
        async with self.lock:
            if self.client is not None:
                return
            url, key, secret = (os.getenv(k, '') for k in _ENV)
            if not (url and key and secret):
                raise ValueError('Set MODAL_URL, MODAL_KEY and MODAL_SECRET to use the Modal backend')
            renderer = await asyncio.to_thread(get_renderer, TRAINED_BASE_MODEL)
            client = httpx.AsyncClient(base_url=url.rstrip('/'), timeout=REQUEST_TIMEOUT_S,
                                       headers={'Modal-Key': key, 'Modal-Secret': secret},
                                       transport=self._http_transport)
            deadline = time.monotonic() + WARM_TIMEOUT_S
            while True:  # a cold replica answers 503 (or refuses) until SGLang is up
                try:
                    if (await client.get('/health')).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                if time.monotonic() > deadline:
                    await client.aclose()
                    raise ValueError('The Modal server did not become ready in 10 minutes')
                await asyncio.sleep(HEALTH_RETRY_S)
            self.renderer, self.tokenizer = renderer, renderer.tokenizer
            self.stop_ids = set(renderer.get_stop_sequences())
            self.client = client

    async def _generate_raw(self, tokens: list[int], max_tokens: int) -> dict:
        """One /generate call, shared by concurrent callers asking for the same tokens and budget."""
        key = (tuple(tokens), max_tokens)
        task = self._calls.get(key)
        if task is None:
            if len(self._calls) > 8:
                self._calls = {k: v for k, v in self._calls.items() if not v.done()}
            task = asyncio.ensure_future(self._post(tokens, max_tokens))
            self._calls[key] = task
        return await asyncio.shield(task)

    async def _post(self, tokens: list[int], max_tokens: int) -> dict:
        started = time.monotonic()
        response = await self.client.post('/generate', json={
            'input_ids': list(tokens),
            'sampling_params': {'temperature': 0, 'max_new_tokens': max_tokens, 'stop_token_ids': sorted(self.stop_ids)},
            'return_logprob': True, 'top_logprobs_num': TOP_K, 'logprob_start_len': -1})
        response.raise_for_status()
        body = response.json()
        server_ms = (body.get('meta_info') or {}).get('e2e_latency')
        print(f'[modal] {(time.monotonic() - started) * 1000:.0f} ms'
              + (f' (server {server_ms * 1000:.0f} ms)' if isinstance(server_ms, (int, float)) else ''), flush=True)
        return body

    async def request(self, tokens, max_tokens, **kwargs):
        """TrainedTransport's sampling interface (`.sequences[0].tokens` / `.stop_reason`), over SGLang."""
        body = await self._generate_raw(tokens, max_tokens)
        finish = ((body.get('meta_info') or {}).get('finish_reason') or {}).get('type')
        return SimpleNamespace(sequences=[SimpleNamespace(tokens=list(body.get('output_ids') or []),
                                                          stop_reason='length' if finish == 'length' else 'stop')])

    async def score_names(self, prefix: list[int]) -> list[float]:
        """First-token logprobs of the six names (ACTIONS order) from the same call `generate` makes."""
        body = await self._generate_raw(prefix, MARK_MAX_TOKENS)
        tops = (body.get('meta_info') or {}).get('output_top_logprobs') or [[]]
        first = {int(entry[1]): float(entry[0]) for entry in (tops[0] or []) if entry and entry[0] is not None}
        return [first.get(label, MISSING_LOGPROB) for label in first_token_labels(self._name_sequences(prefix))]
