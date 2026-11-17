"""Spend control: token-based cost estimates and a crash-safe ledger (data/synth/spend.json).

Every spending step estimates its cost first, calls `SpendLedger.check`, and records the actual
usage afterwards. This module has no network or API-SDK dependency.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

# USD per 1M tokens: (input, cached input read, output). Anthropic rows come from the claude-api
# skill's model table (cached 2026-11-03). Tinker prices live in TINKER_PRICES below (different shape).
PRICES: dict[str, tuple[float, float, float]] = {
    'claude-fable-5-2': (8.00, 0.20, 40.00),
    'claude-opus-5-5': (4.00, 0.20, 20.00),
    'claude-sonnet-5-5': (2.00, 0.10, 10.00),
    # The skill lists no cache-read price for Haiku 5.5; 10% of input is the assumed rate.
    'claude-haiku-5-5': (0.10, 0.01, 0.50),
}

# Tinker, USD per 1M tokens, keyed by base model; separate from PRICES because the shape differs.
TINKER_PRICES: dict[str, dict[str, float]] = {
    'Qwen/Qwen3.6-35B-A3B': {'prefill': 0.45, 'sample': 1.335, 'train': 1.177},
    'Qwen/Qwen3.5-4B': {'prefill': 0.33, 'sample': 1.005, 'train': 0.737},
}


class OverCap(Exception):
    """Spent so far plus the estimate would exceed the cap."""


class NeedsApproval(Exception):
    """One step is estimated over the per-step limit and needs the user's go-ahead."""


class CorruptLedger(Exception):
    """The ledger file exists but is not valid; refusing to reset spend silently."""


CACHE_WRITE_MULTIPLIER = 1.25  # 5-minute cache writes cost 1.25x base input (claude-api skill)


def estimate_cost(model: str, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0,
                  cache_write_tokens: int = 0) -> float:
    """`input_tokens` are the uncached input tokens; cached reads and cache writes are priced separately."""
    inp, cached, out = PRICES[model]
    return (input_tokens * inp + cached_input_tokens * cached + cache_write_tokens * inp * CACHE_WRITE_MULTIPLIER
            + output_tokens * out) / 1_000_000


class SpendLedger:
    def __init__(self, path: Path, cap_usd: float, step_limit_usd: float = 12.0) -> None:
        self.path = Path(path)
        self.cap_usd = cap_usd
        self.step_limit_usd = step_limit_usd
        self.entries: list[dict] = self._load()

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text())
            entries = data['entries']
            if not isinstance(entries, list) or not all(isinstance(e['cost_usd'], (int, float)) for e in entries):
                raise ValueError('bad entries')
            return entries
        except (ValueError, KeyError, TypeError) as exc:
            raise CorruptLedger(
                f'spend ledger {self.path} is corrupt ({type(exc).__name__}); fix or remove it by hand'
            ) from exc

    @property
    def spent(self) -> float:
        return sum(e['cost_usd'] for e in self.entries)

    def check(self, estimate: float, approved: bool = False) -> None:
        """Approval (the user's go-ahead) lifts only the per-step limit, never the cap."""
        if self.spent + estimate > self.cap_usd:
            raise OverCap(
                f'estimate ${estimate:.2f} plus spent ${self.spent:.2f} exceeds the ${self.cap_usd:.2f} cap'
            )
        if estimate > self.step_limit_usd and not approved:
            raise NeedsApproval(
                f'estimate ${estimate:.2f} is over the ${self.step_limit_usd:.2f} per-step limit; ask the user'
            )

    def record(self, model: str, input_tokens: int, output_tokens: int, cached_input_tokens: int,
               label: str, cache_write_tokens: int = 0) -> float:
        cost = estimate_cost(model, input_tokens, output_tokens, cached_input_tokens, cache_write_tokens)
        entry = {'ts': time.time(), 'model': model, 'input_tokens': input_tokens,
                 'output_tokens': output_tokens, 'cached_input_tokens': cached_input_tokens,
                 'cache_write_tokens': cache_write_tokens, 'cost_usd': cost, 'label': label}
        entries = self.entries + [entry]
        self._write(entries)
        self.entries = entries
        return cost

    def record_usd(self, label: str, cost_usd: float, model: str = 'tinker') -> float:
        """Record an already-computed cost (Tinker runs are estimated per token elsewhere)."""
        entry = {'ts': time.time(), 'model': model, 'input_tokens': 0, 'output_tokens': 0,
                 'cached_input_tokens': 0, 'cache_write_tokens': 0, 'cost_usd': cost_usd, 'label': label}
        entries = self.entries + [entry]
        self._write(entries)
        self.entries = entries
        return cost_usd

    def spent_with_prefix(self, prefix: str) -> float:
        return sum(e['cost_usd'] for e in self.entries if str(e.get('label', '')).startswith(prefix))

    def _write(self, entries: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix='.spend-', suffix='.tmp')
        try:
            with os.fdopen(fd, 'w') as f:
                json.dump({'entries': entries}, f, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
