"""The trained checkpoint as a policy: score the six action names, then complete the JSON.

Method (recorded by app.probe_trained, see the design spec's "Probe findings"):
the prompt is the renderer's generation prompt for build_messages(stream) with the
assistant turn prefilled with `{"action": "`. The six names have distinct first
tokens there, so one targeted prompt-log-prob call scores them; the winner's name
tokens are then appended and the rest of the JSON is sampled greedily until the
renderer's end token.
"""
import asyncio
import functools
import importlib
import json
import os
import re
import time
from collections.abc import Callable
from decimal import InvalidOperation

from pydantic import ValidationError

from .action_map import to_actions
from .budget import TRAINED_BASE_MODEL, load_prices
from .contract import PROMPT_CAP_TOKENS
from .contracts import ACTIONS, Decision, Snapshot
from .schema import APP_PROMPT_VERSIONS as PROMPT_VERSIONS, actions_for, build_messages, parse_action
from .tinker_policy import TinkerTransport, normalize_scores

PREFILL = '{"action": "'
PROMPT_TOKEN_CAP = PROMPT_CAP_TOKENS  # the input contract's cap
COMPLETION_MAX_TOKENS = 256
MARK_MAX_TOKENS = 320  # room for MAX_SPANS (8) spans
RENDER_MAX_CHARS = 8 * PROMPT_TOKEN_CAP  # first render; tokens are checked after
TOO_LONG = f'The current text alone exceeds the {PROMPT_TOKEN_CAP:,}-token prompt limit'
_KEY_LIKE = re.compile(r'\btml-[A-Za-z0-9_\-]+')

Renderer = Callable[[int], tuple[str, bool]]


def shrunk_max_chars(text_len: int, tokens: int, cap: int = PROMPT_TOKEN_CAP) -> int:
    """Next render size after a prompt of `tokens` tokens and `text_len` chars missed the cap.

    Shrinks in proportion to the overshoot and always by at least one char, so the loop ends.
    Shared with the synthetic-data generator (app.synth.points).
    """
    return min(text_len - 1, text_len * cap // (tokens + 1))


class PromptTooLong(ValueError):
    def __init__(self, tokens: int):
        super().__init__(f'Model input exceeds the {PROMPT_TOKEN_CAP:,} token limit')
        self.tokens = tokens


# --- Tokenization (shared with app.probe_trained) -----------------------------

@functools.cache
def get_renderer(model_name):
    """Same choice as the friend's tinker_utils.get_renderer: prefer a no-thinking renderer.

    Cached per process: each session builds its own transport, and a cold tokenizer
    load should not count against every session's 45-second prepare deadline.
    """
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    names = model_info.get_recommended_renderer_names(model_name)
    name = next((n for n in names if n.endswith('disable_thinking')), names[0])
    return renderers.get_renderer(name, get_tokenizer(model_name))


def prompt_tokens(renderer, rendered_stream, prefill=PREFILL, version='v1'):
    """Generation prompt for one decision, ending in the partial assistant turn `prefill`."""
    model_input = renderer.build_generation_prompt(build_messages(rendered_stream, version), prefill=prefill)
    tokens = model_input.to_ints()
    if len(tokens) + 1 > PROMPT_TOKEN_CAP:
        raise PromptTooLong(len(tokens))
    return tokens


def action_token_sequences(tokenizer, prefix):
    """Token ids of each action name (and its closing quote) right after `prefix`.

    Raises if appending a name would retokenize the prefix, so scores are taken at
    exactly the boundary the model sees.
    """
    decoded = tokenizer.decode(prefix)
    sequences = {}
    for name in ACTIONS:
        full = tokenizer.encode(decoded + name + '"', add_special_tokens=False)
        if full[:len(prefix)] != prefix:
            raise ValueError(f'Action name {name!r} changes the prefix tokenization')
        tail = full[len(prefix):]
        if tokenizer.decode(tail[-1:]) != '"':
            raise ValueError(f'Action name {name!r} merges with its closing quote')
        sequences[name] = tail[:-1]
    return sequences


def first_token_labels(sequences):
    """First token id per action, in ACTIONS order; raises if two names share one."""
    labels = [sequences[name][0] for name in ACTIONS]
    if len(set(labels)) != len(labels):
        raise ValueError('Two action names share a first token; score full token sequences instead')
    return labels


async def complete_action(transport, tokenizer, prefix, name_tokens, stop_ids, max_tokens=COMPLETION_MAX_TOKENS):
    """Greedily generate the rest of the JSON after `prefix` (which ends in PREFILL) plus `name_tokens`.

    Returns (full_text, parsed_action_or_None, stop_reason, stop_token_seen).
    """
    result = await transport.request(prefix + name_tokens, max_tokens)
    sequence = result.sequences[0]
    generated = list(sequence.tokens)
    stopped = next((i for i, t in enumerate(generated) if t in stop_ids), None)
    if stopped is not None:
        generated = generated[:stopped]
    text = PREFILL + tokenizer.decode(name_tokens + generated, skip_special_tokens=True)
    return text, parse_action(text), sequence.stop_reason, stopped is not None


def safe_reason(exc: Exception) -> str:
    """A failure reason that never carries credentials or provider payloads."""
    # Our own ValueErrors carry readable reasons; these ValueError subclasses can echo
    # provider payloads or model output, so they get the generic reason.
    echoes = (json.JSONDecodeError, ValidationError, UnicodeError)
    if isinstance(exc, ValueError) and not isinstance(exc, echoes):
        reason = str(exc)
    else:
        reason = f'{type(exc).__name__}: scoring or completion unavailable'
    for name in ('TINKER_API_KEY', 'MODAL_KEY', 'MODAL_SECRET'):
        key = os.getenv(name)
        if key:
            reason = reason.replace(key, '[redacted]')
    return _KEY_LIKE.sub('[redacted]', reason)


# --- Transport -----------------------------------------------------------------

class TrainedTransport(TinkerTransport):
    """TinkerTransport bound to the fine-tuned adapter; never falls back to the base model."""

    def __init__(self, store, **kwargs):
        super().__init__(store, **kwargs)
        self.renderer = None
        self.prompt_version = 'v1'  # set by the policy that owns this transport
        self.stop_ids: set[int] = set()
        self._sequences: tuple[tuple[int, ...], dict[str, list[int]]] | None = None

    async def prepare(self):
        if self.client is not None:
            return
        async with self.lock:
            if self.client is not None:
                return
            if not os.getenv('TINKER_API_KEY'):
                raise ValueError('Set TINKER_API_KEY locally to use live Tinker')
            sampler_path = os.getenv('TINKER_SAMPLER_PATH', '')
            if not sampler_path.startswith('tinker://'):
                raise ValueError('Set TINKER_SAMPLER_PATH to the trained sampler path (tinker://...)')
            base_model = os.getenv('TINKER_BASE_MODEL', TRAINED_BASE_MODEL)
            if base_model != TRAINED_BASE_MODEL:
                raise ValueError(f'The trained policy requires TINKER_BASE_MODEL={TRAINED_BASE_MODEL}')
            # Importing tinker takes about a second; on the event loop it would stall every
            # request (and bunch the samples). Import off the loop; the imports below are then cached.
            for name in ('tinker.lib.retry_handler', 'tinker.lib.base_url'):
                await asyncio.to_thread(importlib.import_module, name)
            import tinker
            from tinker.lib.retry_handler import RetryConfig
            await self.check_access()
            try:
                prices = await load_prices(TRAINED_BASE_MODEL)
            except (ValueError, KeyError, InvalidOperation):
                raise ValueError('Tinker pricing for the trained base model is missing or invalid') from None
            renderer = await asyncio.to_thread(get_renderer, base_model)
            service = await asyncio.to_thread(tinker.ServiceClient, api_key=os.environ['TINKER_API_KEY'])
            client = await service.create_sampling_client(
                model_path=sampler_path, base_model=base_model,
                retry_config=RetryConfig(enable_retry_logic=False, enable_stuck_detection=False))
            self.prices = prices
            self.renderer, self.tokenizer = renderer, renderer.tokenizer
            self.stop_ids = set(renderer.get_stop_sequences())
            self.client = client

    def prefix(self, stream_text: str) -> list[int]:
        """Prompt tokens ending in PREFILL; raises PromptTooLong over the 3,000-token cap."""
        return prompt_tokens(self.renderer, stream_text, version=self.prompt_version)

    def fit(self, render: Renderer, max_chars: int = RENDER_MAX_CHARS) -> tuple[str, list[int], bool]:
        """Re-render with fewer (oldest-first dropped) events until the prompt fits the cap.

        `render` is StreamBuilder.render. Returns (stream_text, prefix, dropped).
        Raises ValueError(TOO_LONG) when even the current text alone cannot fit.
        """
        while True:
            try:
                text, dropped = render(max_chars)
            except ValueError:
                raise ValueError(TOO_LONG) from None
            try:
                return text, self.prefix(text), dropped
            except PromptTooLong as exc:
                max_chars = shrunk_max_chars(len(text), exc.tokens)

    def _name_sequences(self, prefix: list[int]) -> dict[str, list[int]]:
        key = tuple(prefix)
        if self._sequences is None or self._sequences[0] != key:
            self._sequences = (key, action_token_sequences(self.tokenizer, prefix))
        return self._sequences[1]

    async def score_names(self, prefix: list[int]) -> list[float]:
        """Log-probabilities of the six names' first tokens, in ACTIONS order."""
        return await self.score(prefix, first_token_labels(self._name_sequences(prefix)))

    async def generate(self, prefix: list[int]) -> str:
        """The whole JSON action, greedily sampled from the prefill (no name forced)."""
        text, _, stop_reason, _ = await complete_action(self, self.tokenizer, prefix, [], self.stop_ids,
                                                        max_tokens=MARK_MAX_TOKENS)
        if stop_reason != 'stop':
            raise ValueError('Action completion was truncated')
        return text

    async def complete(self, prefix: list[int], name: str) -> str:
        """The full JSON action, generated with `name` already filled in."""
        name_tokens = self._name_sequences(prefix)[name]
        text, _, stop_reason, _ = await complete_action(
            self, self.tokenizer, prefix, name_tokens, self.stop_ids,
            max_tokens=MARK_MAX_TOKENS if name == 'mark' else COMPLETION_MAX_TOKENS)
        if stop_reason != 'stop':
            raise ValueError('Action completion was truncated')
        return text

    async def complete_from(self, prefix: list[int], head: str) -> str:
        """The full JSON action, generated with `head` (the text after the prefill) already written."""
        head_tokens = self.tokenizer.encode(head, add_special_tokens=False)
        text, _, stop_reason, _ = await complete_action(self, self.tokenizer, prefix, head_tokens, self.stop_ids)
        if stop_reason != 'stop':
            raise ValueError('Action completion was truncated')
        return text


def speak_without_text(text: str) -> str | None:
    """The source of a speak (respond) the model wrote without its reply, the way past speaks appear in its
    prompt (`{"action": "respond", "source": "lookup_7"}`); None for anything else."""
    m = re.search(r'\{.*\}', text or '', flags=re.DOTALL)
    try:
        raw = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    if isinstance(raw, dict) and raw.get('action') == 'respond' and 'text' not in raw \
            and isinstance(raw.get('source'), str) and re.fullmatch(r'lookup_\d+', raw['source']):
        return raw['source']
    return None


# --- Policy ----------------------------------------------------------------------

def log_unparsed(name: str, text: str) -> None:
    """Print an unparseable completion to the backend console (never into the UI, which shows a
    key-free reason), so a recurring shape can be diagnosed."""
    print(f'[trained policy] unparseable {name} completion: {text[:400]!r}', flush=True)


def repair_v3(obj: dict | None, text: str, tools: list[dict]) -> dict | None:
    """A v3 respond/skip that forgot `source` (the older v2 shape) names the only open lookup."""
    if obj is not None:
        return obj
    m = re.search(r'\{.*\}', text or '', flags=re.DOTALL)
    try:
        raw = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict) or raw.get('action') not in ('respond', 'skip') or 'source' in raw:
        return None
    states = ('ready',) if raw['action'] == 'respond' else ('pending', 'ready', 'failed')
    open_ = [i for i, t in enumerate(tools) if t.get('state') in states]
    if len(open_) != 1 or ('text' if raw['action'] == 'respond' else 'reason') not in raw:
        return None
    return {**raw, 'source': f'lookup_{open_[0]}'}


class TrainedPolicy:
    def __init__(self, transport, prompt_version: str = 'v1'):
        if prompt_version not in PROMPT_VERSIONS:
            raise ValueError(f'unknown prompt version {prompt_version!r}; expected one of {PROMPT_VERSIONS}')
        self.transport = transport
        self.prompt_version = prompt_version
        if hasattr(transport, 'prompt_version'):
            transport.prompt_version = prompt_version

    async def decide(self, snapshot: Snapshot, stream_text: str | Renderer) -> Decision:
        """Score, then complete with the winner prefilled, then map onto an Action.

        `stream_text` is the rendered stream; StreamBuilder.render may be passed
        instead, and is then re-rendered until the prompt fits the token cap.
        Every failure is a visible failed decision with a key-free reason.
        """
        started = time.monotonic()
        decision = Decision(snapshot=snapshot.model_copy(deep=True), provenance='tinker')
        try:
            await asyncio.wait_for(self.transport.prepare(), timeout=getattr(self.transport, 'prepare_timeout_s', 45))
            if callable(stream_text):
                _, prefix, _ = self.transport.fit(stream_text)
            else:
                prefix = self.transport.prefix(stream_text)
            sample = None
            if self.prompt_version in ('v3', 'v4') and hasattr(self.transport, 'generate'):
                # One greedy sample of the whole action runs alongside the scoring call; when it starts
                # with the scored winner it is the completion, so a decision costs one round trip, not two.
                raw_scores, generated = await asyncio.gather(self.transport.score_names(prefix),
                                                             self.transport.generate(prefix), return_exceptions=True)
                if isinstance(raw_scores, BaseException):
                    raise raw_scores
                if not isinstance(generated, BaseException):
                    sample = generated
            else:
                raw_scores = await self.transport.score_names(prefix)
            decision.scores = normalize_scores(raw_scores)
            # v3 has no integrate: the argmax is over its own five names
            # each version picks among its own names that are scored (v4's six; v1/v2 lose integrate)
            names = [a for a in actions_for(self.prompt_version) if a in decision.scores.probabilities]
            name = max(names, key=lambda a: decision.scores.probabilities[a])
            decision.selected_action = name
            tools = [tool.model_dump() for tool in snapshot.tools]
            if name == 'idle':
                # idle has no fields to generate; a paid completion would add nothing.
                parsed = {'action': 'idle'}
            else:
                parsed = self._parse(sample, tools) if sample is not None else None
                if parsed is None or parsed['action'] != name:
                    text = await self.transport.complete(prefix, name)
                    parsed = self._parse(text, tools)
                    source = speak_without_text(text) if parsed is None and name == 'respond' else None
                    if source and hasattr(self.transport, 'complete_from'):
                        # A speak copied from the prompt's history lines carries no reply: ask once more
                        # with the reply's opening already written, so the model only has to fill it in.
                        log_unparsed(name, text)
                        text = await self.transport.complete_from(prefix, f'respond", "source": "{source}", "text": "')
                        parsed = self._parse(text, tools)
                    if parsed is None:
                        log_unparsed(name, text)
                        raise ValueError('Model output is not a valid action')
                if parsed['action'] != name:
                    raise ValueError('Completion changed the selected action')
            decision.actions, dropped = to_actions(parsed, snapshot.text, snapshot.marks, tools,
                                                   version=self.prompt_version)
            decision.action = decision.actions[0]
            decision.reason = '; '.join(dropped)
        except Exception as exc:
            decision.action, decision.actions = None, []
            decision.outcome = 'failed'
            decision.reason = safe_reason(exc)
        decision.latency_ms = (time.monotonic() - started) * 1000
        return decision

    def _parse(self, text: str, tools: list[dict]) -> dict | None:
        parsed = parse_action(text, self.prompt_version)
        return repair_v3(parsed, text, tools) if self.prompt_version in ('v3', 'v4') else parsed
