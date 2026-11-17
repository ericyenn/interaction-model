"""Optional API wrapper (off by default). Nothing in the default path imports this module.

Used only if the user approves API-based scenario writing or labeling. Never prints or logs keys;
exception messages never contain environment values.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable

from .spend import SpendLedger, estimate_cost

KEY_VAR = 'ANTHROPIC_API_KEY'
TRIES = 3
BACKOFF_S = 1.0


class MissingKey(Exception):
    pass


_TRANSIENT_NAMES = {'APIConnectionError', 'APITimeoutError', 'RateLimitError', 'InternalServerError'}


def is_transient(exc: BaseException) -> bool:
    """Rate limits, timeouts, connection errors and 5xx retry; auth and bad-request errors do not."""
    if isinstance(exc, (ConnectionError, TimeoutError)) or type(exc).__name__ in _TRANSIENT_NAMES:
        return True
    code = getattr(exc, 'status_code', None)
    return isinstance(code, int) and (code in (408, 409, 429) or code >= 500)


def _default_client(api_key: str) -> Any:
    import anthropic  # lazy: the module imports without the SDK
    return anthropic.Anthropic(api_key=api_key)


class Teacher:
    def __init__(self, model: str, ledger: SpendLedger, raw_log: Path,
                 client_factory: Callable[[str], Any] | None = None,
                 env_path: Path | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
        self.model = model
        self.ledger = ledger
        self.raw_log = Path(raw_log)
        self._factory = client_factory or _default_client
        self._sleep = sleep
        self._client: Any = None
        self._load_env(env_path)

    @staticmethod
    def _load_env(env_path: Path | None) -> None:
        from dotenv import dotenv_values, find_dotenv  # values go to os.environ only, never printed
        path = str(env_path) if env_path is not None else find_dotenv(usecwd=True)
        if path and Path(path).exists():
            for k, v in dotenv_values(path).items():
                if v is not None and k not in os.environ:
                    os.environ[k] = v

    def _get_client(self) -> Any:
        if self._client is None:
            key = os.environ.get(KEY_VAR)
            if not key:
                raise MissingKey(f'{KEY_VAR} is not set; add it to .env to use the API path')
            self._client = self._factory(key)
        return self._client

    def complete(self, system: str, user: str, max_tokens: int, cache_system: bool = True, approved: bool = False) -> str:
        client = self._get_client()
        est_in = (len(system) + len(user)) // 4 + 1
        self.ledger.check(estimate_cost(self.model, est_in, max_tokens), approved=approved)
        sys_block: dict = {'type': 'text', 'text': system}
        if cache_system:
            sys_block['cache_control'] = {'type': 'ephemeral'}
        last: Exception | None = None
        resp = None
        for attempt in range(TRIES):
            try:
                resp = client.messages.create(model=self.model, max_tokens=max_tokens, system=[sys_block],
                                              messages=[{'role': 'user', 'content': user}])
                break
            except Exception as exc:
                last = exc
                if not is_transient(exc):
                    raise RuntimeError(f'API call failed (not retried): {type(exc).__name__}') from None
                if attempt < TRIES - 1:
                    self._sleep(BACKOFF_S * 2 ** attempt)
        if resp is None:
            raise RuntimeError(f'API call failed after {TRIES} tries: {type(last).__name__}') from None
        text = ''.join(b.text for b in resp.content if getattr(b, 'type', '') == 'text')
        u = resp.usage
        cached = getattr(u, 'cache_read_input_tokens', 0) or 0
        written = getattr(u, 'cache_creation_input_tokens', 0) or 0
        self.raw_log.parent.mkdir(parents=True, exist_ok=True)
        with self.raw_log.open('a') as f:  # log first: a paid response is never lost if record fails
            f.write(json.dumps({'request_id': getattr(resp, 'id', None), 'model': self.model,
                                'system': system, 'user': user, 'response': text}) + '\n')
        self.ledger.record(self.model, u.input_tokens, u.output_tokens, cached, f'teacher:{self.model}',
                           cache_write_tokens=written)
        return text
