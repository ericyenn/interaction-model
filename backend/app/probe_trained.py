"""Opt-in capped probe of the trained checkpoint: prefill, name tokens, scoring.

Run: cd backend && uv run python -m app.probe_trained --max-usd 0.05

It answers, for one fixture stream, whether the sampler continues a partial
assistant turn ending in `{"action": "`, whether the six action names have
distinct first tokens there, which scoring method works, and what action the
model completes. Every paid call goes through TinkerTransport.request, so it
reserves an upper bound in the ledger and has the 45-second deadline.
"""
import argparse
import asyncio
import json
import os
import re
import sys
from decimal import Decimal
from pathlib import Path

from .budget import TRAINED_BASE_MODEL, load_prices
from .contracts import ACTIONS
from .main import ROOT
from .model_schema import Event, PriorAction, build_messages, render_stream
from .store import Store
from .tinker_policy import TinkerTransport, normalize_scores
from .trained_policy import (  # shared with the trained policy
    PREFILL, action_token_sequences, complete_action, first_token_labels, get_renderer, prompt_tokens,
)

FIXTURES = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'stream_samples.jsonl'
PROBE_ROW_ID = 'dr025_r0_d1'  # mark_entity: gold is a mark of "October 5th"
COMPLETION_MAX_TOKENS = 96


def check_training_alignment(renderer, rendered_stream, gold_text, prefix):
    """The training example for this row must start with exactly `prefix` plus the gold name."""
    messages = build_messages(rendered_stream) + [{'role': 'assistant', 'content': gold_text}]
    model_input, _ = renderer.build_supervised_example(messages)
    trained = model_input.to_ints()
    gold_name = json.loads(gold_text)['action']
    name_tokens = action_token_sequences(renderer.tokenizer, prefix)[gold_name]
    return trained[:len(prefix) + len(name_tokens)] == prefix + name_tokens


# --- Fixture helpers ----------------------------------------------------------

_EVENT = re.compile(
    r'<stream_event index=(\d+) t\+(\d+)ms source=(user|tool) state=(active|paused) revised=(true|false)'
    r'(?: tool_id=(\S+) status=(\S+))?>\n(.*?)\n</stream_event>'
    r'|<assistant_action after=(\d+)>(.*?)</assistant_action>',
    re.DOTALL,
)


def stream_from_rendered(content):
    """Recover (events, prior) from a training row's user message so it can be re-rendered."""
    events, prior = [], []
    body = content.split('<current_text>')[0]
    for m in _EVENT.finditer(body):
        if m.group(9) is not None:
            prior.append(PriorAction(after_index=int(m.group(9)), action=json.loads(m.group(10))))
        else:
            events.append(Event(index=int(m.group(1)), t_ms=int(m.group(2)), source=m.group(3), state=m.group(4),
                                revised=m.group(5) == 'true', text=m.group(8), tool_id=m.group(6), status=m.group(7)))
    if render_stream(events, prior) != content:
        raise ValueError('Fixture stream does not re-render byte for byte')
    return events, prior


def load_row(row_id=PROBE_ROW_ID):
    for line in FIXTURES.read_text().splitlines():
        row = json.loads(line)
        if row['id'] == row_id:
            return row
    raise ValueError(f'Fixture row {row_id} not found')


# --- Probe --------------------------------------------------------------------

async def connect(transport, sampler_path, base_model):
    import tinker
    from tinker.lib.retry_handler import RetryConfig
    await transport.check_access()
    transport.prices = await load_prices(TRAINED_BASE_MODEL)
    service = await asyncio.to_thread(tinker.ServiceClient, api_key=os.environ['TINKER_API_KEY'])
    transport.client = await service.create_sampling_client(
        model_path=sampler_path, base_model=base_model,
        retry_config=RetryConfig(enable_retry_logic=False, enable_stuck_detection=False))


async def run(max_usd):
    limit = Decimal(max_usd)
    if not limit.is_finite() or limit <= 0 or limit > Decimal('.05'):
        raise SystemExit('Probe sublimit must be positive and at most $0.05')
    if not os.getenv('TINKER_API_KEY'):
        raise SystemExit('Set TINKER_API_KEY locally to use live Tinker')
    sampler_path = os.getenv('TINKER_SAMPLER_PATH', '')
    base_model = os.getenv('TINKER_BASE_MODEL', TRAINED_BASE_MODEL)
    if not sampler_path.startswith('tinker://'):
        raise SystemExit('Set TINKER_SAMPLER_PATH to the trained sampler path (tinker://...)')
    if base_model != TRAINED_BASE_MODEL:
        raise SystemExit(f'This probe requires TINKER_BASE_MODEL={TRAINED_BASE_MODEL}')

    row = load_row()
    events, prior = stream_from_rendered(row['messages'][1]['content'])
    rendered = render_stream(events, prior)
    gold = row['messages'][2]['content']

    renderer = get_renderer(base_model)
    tokenizer = renderer.tokenizer
    prefix = prompt_tokens(renderer, rendered)
    sequences = action_token_sequences(tokenizer, prefix)
    stop_ids = set(renderer.get_stop_sequences())
    print(f'Fixture row: {row["id"]} ({row["tag"]}); gold: {gold}')
    print(f'Renderer: {type(renderer).__name__}; prompt tokens with prefill: {len(prefix)}')
    print(f'Prefill tokens {PREFILL!r}: {prefix[-4:]} = {[tokenizer.decode([t]) for t in prefix[-4:]]}')
    for name in ACTIONS:
        print(f'  {name:9s} -> {sequences[name]} {[tokenizer.decode([t]) for t in sequences[name]]}')
    labels = first_token_labels(sequences)
    print('Distinct first tokens: yes')
    if not check_training_alignment(renderer, rendered, gold, prefix):
        raise ValueError('Prefill tokens differ from the training tokenization of the gold answer')
    print('Training alignment (supervised tokens = prompt + prefill + gold name): yes')

    store = Store(os.getenv('INTERACTION_DB', str(ROOT / 'data/playground.sqlite')))
    transport = TinkerTransport(store, max_usd=limit)
    transport.tokenizer = tokenizer
    await asyncio.wait_for(connect(transport, sampler_path, base_model), timeout=45)
    print('Sampling client from adapter path: created')

    # (1) Targeted prompt log-probs for the six first tokens at the prefill boundary.
    logprobs = await transport.score(prefix, labels)
    scores = normalize_scores(logprobs)
    print('Scoring method: targeted prompt log-probs of first tokens (TinkerTransport.score)')
    for name in ACTIONS:
        print(f'  {name:9s} logprob {scores.logprobs[name]:9.4f}  p {scores.probabilities[name]:.4f}')
    print(f'Outside-label mass: {scores.outside_mass:.6f}')
    chosen = max(ACTIONS, key=lambda a: scores.probabilities[a])
    print(f'Chosen (argmax): {chosen}')

    # (2) Free greedy continuation from the bare prefill: does the sampler continue it?
    free_text, free_action, free_reason, free_stopped = await complete_action(
        transport, tokenizer, prefix, [], stop_ids, COMPLETION_MAX_TOKENS)
    print(f'Prefill continuation (bare {PREFILL!r}): stop_reason={free_reason}, stop token seen={free_stopped}')
    print(f'  text: {free_text}')
    print(f'  parsed: {json.dumps(free_action) if free_action else "invalid"}')

    # (3) Score-then-complete: continue after the prefill plus the chosen name.
    text, action, reason, stopped = await complete_action(
        transport, tokenizer, prefix, sequences[chosen], stop_ids, COMPLETION_MAX_TOKENS)
    print(f'Completion with chosen name pre-filled: stop_reason={reason}, stop token seen={stopped}')
    print(f'  text: {text}')
    print(f'  parsed: {json.dumps(action) if action else "invalid"}')
    print(f'Matches gold: {"yes" if action == json.loads(gold) else "no"}')
    print(f'Probe upper-bound spend: ${transport.dispatched:.6f} (cap ${limit})')
    print(f'Ledger committed upper bound (all time): ${store.usage()["committed_usd"]:.6f}')

    ok = (free_action is not None and free_action.get('action') == chosen
          and action is not None and action.get('action') == chosen)
    if not ok:
        print('Probe failed: prefill continuation or completion did not yield the chosen action')
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--max-usd', default='0.05')
    try:
        asyncio.run(run(parser.parse_args().max_usd))
    except SystemExit:
        raise
    except Exception as exc:
        # Provider exception strings may contain credentials or request payloads.
        detail = str(exc) if isinstance(exc, ValueError) else 'details withheld'
        print(f'Probe failed: {type(exc).__name__}: {detail}', file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
